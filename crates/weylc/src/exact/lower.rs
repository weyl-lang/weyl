//! Exact statements as the prover and the solver take them: the terms of `solve` and
//! `theorem` declarations lowered to ribbon-algebra terms.
//!
//! A term is read by its shape alone. `F[g, h]` is a basis label, `S[·]` and `T[·]` the
//! modular maps, `A[K]` the boundary algebra of a subgroup, `Ω` the vacuum, and
//! `1/|N| Σ_{h₁, h₂ ∈ N} F[h₁, h₂]` a normalized sum; factors side by side multiply.

use weyl_hir::hir::{
    Equation, GroupRange, ParamKind, ProofSource as DeclaredProof, TheoremDecl, TheoremStep,
};
use weyl_lean::ir::{Claim, GroupTerm, Kind, Param, ProofSource, Prop, SumTerm, Term, Theorem};
use weyl_syntax::ast::term::{Operator, Relation, Script, Term as Written};

/// Why a declaration is not an exact statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowerError {
    pub message: String,
    /// The name that is not bound, when that is the problem.
    pub unbound: Option<String>,
}

impl LowerError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unbound: None,
        }
    }

    fn unbound(name: &str, what: &str) -> Self {
        Self {
            message: format!("`{name}` is not {what}"),
            unbound: Some(name.to_string()),
        }
    }
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// What names mean while a term is read.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub group: String,
    pub subgroups: Vec<String>,
    /// Quantified group elements.
    pub elements: Vec<String>,
    /// Names introduced by `define`, with their terms.
    pub defines: Vec<(String, Term)>,
    /// Unknown elements (in `solve` statements).
    pub unknowns: Vec<String>,
    /// Cocycle parameters.
    pub cocycles: Vec<String>,
}

struct Reader<'a> {
    scope: &'a Scope,
    /// Summation variables in scope.
    bound: Vec<String>,
}

fn is_inverse(script: &Script) -> bool {
    matches!(
        script,
        Script::Sup(entries)
            if matches!(entries.as_slice(), [Written::Negate(one)] if one.integer() == Some(1))
    )
}

impl Reader<'_> {
    fn is_element(&self, name: &str) -> bool {
        self.scope.elements.iter().any(|e| e == name) || self.bound.iter().any(|b| b == name)
    }

    fn is_domain(&self, name: &str) -> bool {
        name == self.scope.group || self.scope.subgroups.iter().any(|s| s == name)
    }

    fn group(&self, term: &Written) -> Result<GroupTerm, LowerError> {
        match term {
            Written::Number(_) if term.integer() == Some(1) => Ok(GroupTerm::One),
            Written::Name(name) if self.is_element(name) => Ok(GroupTerm::Var(name.to_string())),
            Written::Name(name) => Err(LowerError::unbound(name, "a group element in scope")),
            Written::Paren(inner) if inner.len() == 1 => self.group(&inner[0]),
            Written::Scripted { base, scripts } if scripts.iter().all(is_inverse) => {
                let base = self.group(base)?;
                Ok(scripts.iter().fold(base, |g, _| g.inv()))
            }
            Written::Product(factors) => {
                let mut factors = factors.iter();
                let first = self.group(factors.next().expect("a product has factors"))?;
                factors.try_fold(first, |product, factor| {
                    Ok(product.times(self.group(factor)?))
                })
            }
            Written::Binary {
                operator: Operator::Dot | Operator::Star,
                lhs,
                rhs,
            } => Ok(self.group(lhs)?.times(self.group(rhs)?)),
            _ => Err(LowerError::new("expected a group element")),
        }
    }

    /// `|N|` of a declared group or subgroup.
    fn cardinality(&self, term: &Written) -> Result<String, LowerError> {
        match term {
            Written::Norm(inside) => match inside.as_slice() {
                [Written::Name(name)] if self.is_domain(name) => Ok(name.to_string()),
                [Written::Name(name)] => {
                    Err(LowerError::unbound(name, "a group or subgroup parameter"))
                }
                _ => Err(LowerError::new("expected a group or subgroup")),
            },
            _ => Err(LowerError::new(
                "a term cannot start with a number other than `1/|…|`",
            )),
        }
    }

    /// `Σ_{binders} [alt_μ(a, b)] F[g, h]`, times the factors written after the label.
    fn sum(
        &mut self,
        inv_card: Option<String>,
        binders: &[Written],
        body: Option<&Written>,
    ) -> Result<Term, LowerError> {
        let mut bound: Vec<(String, String)> = Vec::new();
        for binder in Written::binders(binders) {
            let domain = match binder.range {
                Some((Relation::In, Written::Name(domain))) => domain,
                Some((Relation::In, _)) => {
                    return Err(LowerError::new("expected a group or subgroup"));
                }
                _ => return Err(LowerError::new("expected `∈`")),
            };
            if !self.is_domain(domain) {
                return Err(LowerError::unbound(domain, "a group or subgroup parameter"));
            }
            for variable in binder.variables {
                let name = variable
                    .name()
                    .ok_or_else(|| LowerError::new("expected a summation variable"))?;
                bound.push((name.to_string(), domain.to_string()));
            }
        }
        let factors = body
            .map(Written::factors)
            .ok_or_else(|| LowerError::new("expected a ribbon term"))?;
        let depth = self.bound.len();
        self.bound.extend(bound.iter().map(|(v, _)| v.clone()));
        let inside = (|| {
            let mut at = 0;
            let alt = match factors.first() {
                Some(Written::Apply {
                    head,
                    square: false,
                    args,
                }) if matches!(&**head, Written::Scripted { base, .. } if base.is_name("alt")) => {
                    let Written::Scripted { scripts, .. } = &**head else {
                        unreachable!("matched above")
                    };
                    let mu = match scripts.as_slice() {
                        [Script::Sub(entries)] => match entries.as_slice() {
                            [Written::Name(mu)] => mu.to_string(),
                            _ => return Err(LowerError::new("expected a cocycle after `alt_`")),
                        },
                        _ => return Err(LowerError::new("expected a cocycle after `alt_`")),
                    };
                    if !self.scope.cocycles.contains(&mu) {
                        return Err(LowerError::unbound(&mu, "a cocycle parameter"));
                    }
                    let [a, b] = args.as_slice() else {
                        return Err(LowerError::new("expected `,` in `alt_μ(a, b)`"));
                    };
                    at = 1;
                    Some((mu, self.group(a)?, self.group(b)?))
                }
                _ => None,
            };
            let label = factors
                .get(at)
                .ok_or_else(|| LowerError::new("expected a ribbon term"))?;
            Ok((alt, self.ribbon(label)?, at + 1))
        })();
        self.bound.truncate(depth);
        let (alt, label, rest) = inside?;
        let sum = match label {
            Term::Label(g, h) => Term::Sum(Box::new(SumTerm {
                inv_card,
                binders: bound,
                alt,
                g,
                h,
            })),
            other => {
                return Err(LowerError::new(format!(
                    "a sum runs over basis elements `F[g, h]`, not `{other}`"
                )));
            }
        };
        match &factors[rest..] {
            [] => Ok(sum),
            after => Ok(sum.times(self.product(after, None)?)),
        }
    }

    /// Factors side by side. `normalized` is the `N` of a `1/|N|` written before them,
    /// which the sum that follows takes.
    fn product(
        &mut self,
        factors: &[Written],
        mut normalized: Option<String>,
    ) -> Result<Term, LowerError> {
        let mut product: Option<Term> = None;
        for factor in factors {
            let term = match factor {
                Written::Big {
                    product: false,
                    binders,
                    body,
                } => self.sum(normalized.take(), binders, body.as_deref())?,
                _ if normalized.is_some() => return Err(LowerError::new("expected `Σ`")),
                Written::Binary {
                    operator: Operator::Divide,
                    lhs,
                    rhs,
                } if lhs.integer() == Some(1) && matches!(&**rhs, Written::Norm(_)) => {
                    normalized = Some(self.cardinality(rhs)?);
                    continue;
                }
                other => self.ribbon(other)?,
            };
            product = Some(match product {
                Some(product) => product.times(term),
                None => term,
            });
        }
        match (product, normalized) {
            (Some(product), None) => Ok(product),
            (_, Some(_)) => Err(LowerError::new("expected `Σ`")),
            (None, None) => Err(LowerError::new("expected a ribbon term")),
        }
    }

    fn one<'t>(&self, args: &'t [Written], what: &str) -> Result<&'t Written, LowerError> {
        match args {
            [arg] => Ok(arg),
            _ => Err(LowerError::new(format!("expected one term in `{what}[…]`"))),
        }
    }

    fn ribbon(&mut self, term: &Written) -> Result<Term, LowerError> {
        match term {
            Written::Product(factors) => self.product(factors, None),
            Written::Big { product: false, .. } => self.product(std::slice::from_ref(term), None),
            Written::Binary {
                operator: Operator::Dot | Operator::Star,
                lhs,
                rhs,
            } => Ok(self.ribbon(lhs)?.times(self.ribbon(rhs)?)),
            Written::Binary {
                operator: Operator::Divide,
                lhs,
                rhs,
            } if lhs.integer() == Some(1) => match rhs.factors() {
                [norm, rest @ ..] => {
                    let normalized = self.cardinality(norm)?;
                    self.product(rest, Some(normalized))
                }
                [] => Err(LowerError::new("expected `|`")),
            },
            Written::Number(_) => Err(LowerError::new(
                "a term cannot start with a number other than `1/|…|`",
            )),
            Written::Paren(inner) if inner.len() == 1 => self.ribbon(&inner[0]),
            Written::Name(name) => {
                let defined = self.scope.defines.iter().rev().find(|(n, _)| n == name);
                match defined {
                    Some((_, term)) => Ok(term.clone()),
                    None if self.scope.unknowns.iter().any(|u| u == name) => {
                        Ok(Term::Unknown(name.to_string()))
                    }
                    None if name == "Ω" => Ok(Term::Vacuum),
                    None => Err(LowerError::unbound(name, "a defined ribbon element")),
                }
            }
            Written::Apply {
                head,
                square: true,
                args,
            } => {
                let Some(name) = head.name() else {
                    return Err(LowerError::new("expected a ribbon term"));
                };
                let defined = self.scope.defines.iter().any(|(n, _)| n == name);
                match name {
                    "ground" if !self.scope.unknowns.is_empty() => {
                        Ok(Term::Ground(Box::new(self.ribbon(self.one(args, name)?)?)))
                    }
                    "S" => Ok(self.ribbon(self.one(args, name)?)?.s()),
                    "T" => Ok(self.ribbon(self.one(args, name)?)?.t()),
                    "F" => match args.as_slice() {
                        [g, h] => Ok(Term::Label(self.group(g)?, self.group(h)?)),
                        _ => Err(LowerError::new("expected `,` in `F[g, h]`")),
                    },
                    "A" if !defined => match self.one(args, name)? {
                        Written::Name(subgroup)
                            if self.scope.subgroups.iter().any(|s| s == subgroup) =>
                        {
                            Ok(Term::Boundary(subgroup.to_string()))
                        }
                        Written::Name(subgroup) => {
                            Err(LowerError::unbound(subgroup, "a subgroup parameter"))
                        }
                        _ => Err(LowerError::new("expected a subgroup")),
                    },
                    _ => Err(LowerError::unbound(name, "a defined ribbon element")),
                }
            }
            Written::Apply {
                head,
                square: false,
                args,
            } => match args.as_slice() {
                [arg] => Ok(self.ribbon(head)?.times(self.ribbon(arg)?)),
                _ => Err(LowerError::new("expected a ribbon term")),
            },
            _ => Err(LowerError::new("expected a ribbon term")),
        }
    }
}

/// A ribbon term.
pub fn term(written: &Written, scope: &Scope) -> Result<Term, LowerError> {
    Reader {
        scope,
        bound: Vec::new(),
    }
    .ribbon(written)
}

/// An equation between group elements, if both sides are; otherwise between ribbon terms.
pub fn equation(equation: &Equation, scope: &Scope) -> Result<Prop, LowerError> {
    let mut reader = Reader {
        scope,
        bound: Vec::new(),
    };
    if let (Ok(a), Ok(b)) = (reader.group(&equation.lhs), reader.group(&equation.rhs)) {
        return Ok(Prop::GroupEq(a, b));
    }
    let (a, b) = (reader.ribbon(&equation.lhs)?, reader.ribbon(&equation.rhs)?);
    if a.sort() != b.sort() {
        return Err(LowerError::new(
            "an equation between a basis label and an algebra element",
        ));
    }
    a.sort().map_err(LowerError::new)?;
    Ok(Prop::Eq(a, b))
}

/// The root of unity `e^{2πi·num/den}` in front of a term (`−`, `i`, `ζₙ`, `ζₙ^k`, or a
/// product of those), reduced, and the factors after it. The reduced order may not exceed
/// `max_order`.
pub fn root_of_unity(
    written: &Written,
    max_order: u32,
) -> Result<(i64, u32, Vec<Written>), String> {
    fn flatten<'t>(term: &'t Written, signs: &mut u32, out: &mut Vec<&'t Written>) {
        match term {
            Written::Negate(inner) => {
                *signs += 1;
                flatten(inner, signs, out);
            }
            Written::Product(factors) => {
                for factor in factors {
                    flatten(factor, signs, out);
                }
            }
            Written::Binary {
                operator: Operator::Dot | Operator::Star,
                lhs,
                rhs,
            } => {
                flatten(lhs, signs, out);
                flatten(rhs, signs, out);
            }
            other => out.push(other),
        }
    }
    let unreadable = || "cannot read the root of unity".to_string();
    /// `ζ₄` as `4`; `ζ` as `None`.
    fn zeta(name: &str) -> Option<Option<u32>> {
        let digits = name.strip_prefix('ζ')?;
        if digits.is_empty() {
            return Some(None);
        }
        let mut order = 0u32;
        for c in digits.chars() {
            let digit = "₀₁₂₃₄₅₆₇₈₉".chars().position(|d| d == c)?;
            order = order.checked_mul(10)?.checked_add(digit as u32)?;
        }
        Some(Some(order))
    }
    let exponent = |entries: &[Written]| -> Option<i64> {
        match entries {
            [Written::Negate(k)] => Some(-i64::try_from(k.integer()?).ok()?),
            [k] => i64::try_from(k.integer()?).ok(),
            _ => None,
        }
    };
    let (mut signs, mut factors) = (0, Vec::new());
    flatten(written, &mut signs, &mut factors);
    let mut roots: Vec<(i64, u32)> = vec![(1, 2); signs as usize];
    let mut rest = 0;
    for (at, factor) in factors.iter().enumerate() {
        let root = match factor {
            Written::Name(name) if name == "i" && at + 1 < factors.len() => (1, 4),
            Written::Name(name) => match zeta(name) {
                Some(order) => (1, order.ok_or_else(unreadable)?),
                None => break,
            },
            Written::Scripted { base, scripts } => {
                let Some(mut order) = base.name().and_then(zeta) else {
                    break;
                };
                let mut power = 1;
                for script in scripts {
                    match script {
                        Script::Sub(entries) if order.is_none() => {
                            let [n] = entries.as_slice() else {
                                return Err(unreadable());
                            };
                            order = Some(
                                n.integer()
                                    .and_then(|n| u32::try_from(n).ok())
                                    .ok_or_else(unreadable)?,
                            );
                        }
                        Script::Sup(entries) => {
                            power = exponent(entries).ok_or_else(unreadable)?;
                        }
                        _ => return Err(unreadable()),
                    }
                }
                (power, order.ok_or_else(unreadable)?)
            }
            _ => break,
        };
        if root.1 == 0 {
            return Err(unreadable());
        }
        roots.push(root);
        rest = at + 1;
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (mut num, mut den) = (0i64, 1u32);
    for (k, m) in roots {
        let order = u64::from(den / gcd(den, m)) * u64::from(m);
        let order = u32::try_from(order)
            .ok()
            .filter(|&order| order <= max_order)
            .ok_or_else(|| {
                format!("roots of unity of order above {max_order} are not supported")
            })?;
        let total =
            (num * i64::from(order / den) + k * i64::from(order / m)).rem_euclid(i64::from(order));
        let common = gcd(total.unsigned_abs() as u32, order).max(1);
        (num, den) = if total == 0 {
            (0, 1)
        } else {
            (total / i64::from(common), order / common)
        };
    }
    Ok((
        num,
        den,
        factors[rest..].iter().map(|f| (*f).clone()).collect(),
    ))
}

fn kind(kind: &ParamKind) -> Kind {
    match kind {
        ParamKind::FiniteGroup => Kind::FiniteGroup,
        ParamKind::SubgroupOf(of) => Kind::SubgroupOf(of.to_string()),
        ParamKind::AbelianSubgroupOf(of) => Kind::AbelianSubgroupOf(of.to_string()),
        ParamKind::Cocycle(on) => Kind::Cocycle(on.to_string()),
        ParamKind::FusionCategory => Kind::FusionCategory,
        ParamKind::Topo => Kind::Topo,
        ParamKind::LagAlg(of) => Kind::LagAlg(of.to_string()),
    }
}

/// A theorem declaration as the prover takes it. `default_name` names a theorem written
/// without one; `declared` gives the kind of a parameter the quantifier names without
/// one.
pub fn theorem(
    decl: &TheoremDecl,
    default_name: &str,
    declared: impl Fn(&str) -> Kind,
) -> Result<Theorem, LowerError> {
    let mut theorem = Theorem {
        name: decl
            .name
            .as_ref()
            .map_or_else(|| default_name.to_string(), ToString::to_string),
        params: Vec::new(),
        claims: Vec::new(),
        proof: match &decl.proof {
            None | Some(DeclaredProof::Automatic { minutes: None }) => {
                ProofSource::Auto { minutes: 60 }
            }
            Some(DeclaredProof::Automatic {
                minutes: Some(minutes),
            }) => ProofSource::Auto { minutes: *minutes },
            Some(DeclaredProof::Axiom { cite }) => ProofSource::Axiom { cite: cite.clone() },
            Some(DeclaredProof::Lean { path }) => ProofSource::LeanFile { path: path.clone() },
        },
        falsify: Vec::new(),
    };
    let mut scope = Scope::default();
    for param in &decl.params {
        let kind = param
            .kind
            .as_ref()
            .map_or_else(|| declared(&param.name), kind);
        match &kind {
            Kind::FiniteGroup => scope.group = param.name.to_string(),
            Kind::SubgroupOf(_) | Kind::AbelianSubgroupOf(_) => {
                scope.subgroups.push(param.name.to_string());
            }
            Kind::Cocycle(_) => scope.cocycles.push(param.name.to_string()),
            Kind::FusionCategory | Kind::Topo | Kind::LagAlg(_) => {}
        }
        theorem.params.push(Param {
            name: param.name.to_string(),
            kind,
        });
    }
    if scope.group.is_empty()
        && (!decl.steps.is_empty() || decl.proof.is_some() || decl.falsify.is_some())
    {
        return Err(LowerError::new(
            "a theorem needs `for all G : finite group` before anything else",
        ));
    }
    for step in &decl.steps {
        match step {
            TheoremStep::Define(name, value) => {
                let value = term(value, &scope)?;
                scope.defines.push((name.to_string(), value));
            }
            TheoremStep::Claim(claim) => {
                let mut inner = scope.clone();
                if let Some((elements, group)) = &claim.elements {
                    if *group != scope.group {
                        return Err(LowerError::new(format!(
                            "claims quantify over elements of `{}`",
                            scope.group
                        )));
                    }
                    inner
                        .elements
                        .extend(elements.iter().map(ToString::to_string));
                }
                let hypotheses = claim
                    .hypotheses
                    .iter()
                    .map(|hypothesis| equation(hypothesis, &inner))
                    .collect::<Result<Vec<_>, _>>()?;
                for conclusion in &claim.conclusions {
                    let conclusion = equation(conclusion, &inner)?;
                    theorem.claims.push(Claim {
                        name: format!("claim{}", theorem.claims.len() + 1),
                        elements: inner.elements.clone(),
                        hypotheses: hypotheses.clone(),
                        conclusion,
                    });
                }
            }
        }
    }
    if let Some(falsify) = &decl.falsify {
        match &falsify.range {
            GroupRange::AnyOf(instances) if falsify.name == scope.group => {
                theorem.falsify = instances.clone();
            }
            _ => {
                return Err(LowerError::new(format!(
                    "expected `falsify on {} ∈ {{…}}`",
                    scope.group
                )));
            }
        }
    }
    theorem.validate().map_err(LowerError::new)?;
    Ok(theorem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use weyl_hir::hir::Item;
    use weyl_lean::library;

    fn read(text: &str, default_name: &str) -> Result<Theorem, String> {
        let file = weyl_syntax::FileId(0);
        let parsed = weyl_syntax::parse(text, file);
        let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), file);
        if let Some(error) = parsed
            .diagnostics
            .iter()
            .chain(&declared.diagnostics)
            .find(|d| d.severity == weyl_syntax::Severity::Error)
        {
            return Err(error.message.clone());
        }
        let decl = declared
            .module
            .statements()
            .find_map(|(item, _)| match item {
                Item::Theorem(decl) => Some(decl.clone()),
                _ => None,
            })
            .ok_or("no theorem")?;
        theorem(&decl, default_name, |_| Kind::FiniteGroup).map_err(|e| e.message)
    }

    const SSB: &str = "theorem ssb_boundary:
  for all G : finite group,  H : subgroup of G
  define A ≔ 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]        -- F[g, h] 是 Ribbon(G) 的基
  define Ω ≔ 1/|G| Σ_{h ∈ G} F[1, h]
  claim  A A = A
  claim  A Ω = Ω
  claim  S[A] = A   and   T[A] = A
  prove automatically within 2 h
  falsify on G ∈ {S₃, D₄, Q₈, A₄}";

    #[test]
    fn the_design_example_lowers() {
        let theorem = read(SSB, "unnamed").unwrap();
        assert_eq!(theorem.name, "ssb_boundary");
        assert_eq!(theorem.params.len(), 2);
        assert_eq!(theorem.claims.len(), 4);
        assert_eq!(theorem.proof, ProofSource::Auto { minutes: 120 });
        assert_eq!(theorem.falsify, ["S₃", "D₄", "Q₈", "A₄"]);
        let text = theorem.claims[0].conclusion.to_string();
        assert_eq!(
            text,
            "1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂] (1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]) = 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]"
        );
        assert!(
            theorem.claims[1]
                .conclusion
                .to_string()
                .ends_with("= 1/|G| Σ_{h ∈ G} F[1, h]")
        );
        assert!(
            theorem.claims[3]
                .conclusion
                .to_string()
                .starts_with("T[1/|H| Σ")
        );
    }

    #[test]
    fn printed_theorems_read_back() {
        for theorem in library::all() {
            let text = theorem.to_string();
            let lowered =
                read(&text, "unnamed").unwrap_or_else(|e| panic!("{}: {e}\n{text}", theorem.name));
            assert_eq!(lowered.params, theorem.params);
            assert_eq!(lowered.falsify, theorem.falsify);
            assert_eq!(lowered.proof, theorem.proof);
            let props = |t: &Theorem| -> Vec<(Vec<Prop>, Prop)> {
                t.claims
                    .iter()
                    .map(|c| (c.hypotheses.clone(), c.conclusion.clone()))
                    .collect()
            };
            assert_eq!(props(&lowered), props(&theorem), "{}", theorem.name);
        }
    }

    #[test]
    fn malformed_theorems_are_refused_with_a_reason() {
        let cases = [
            (
                "theorem t:\n  claim S[F[g, h]] = F[g, h]",
                "needs `for all G : finite group`",
            ),
            (
                "theorem t:\n  for all G : finite group\n  claim  A[H] = Ω",
                "`H` is not a subgroup parameter",
            ),
            ("theorem t:\n  for all G : finite group", "claims nothing"),
            (
                "theorem t:\n  for all G : finite group\n  define A ≔ Σ_{h ∈ K} F[h, h]\n  claim A = A",
                "`K` is not a group or subgroup",
            ),
            (
                "theorem t:\n  for all G : finite group\n  claim for all g ∈ G: F[g, g] = Ω",
                "between a basis label and an algebra element",
            ),
        ];
        for (text, reason) in cases {
            let err = read(text, "t").unwrap_err();
            assert!(err.contains(reason), "{text}\n→ {err}");
        }
        for text in [
            "theorem t:\n  for all G = S₃\n  claim A = A",
            "theorem t:\n  for all G : finite group, x : small parameter\n  claim A = A",
            "theorem t:\n  for all G : finite group\n  prove automatically within 2 parsecs",
        ] {
            assert!(read(text, "t").is_err(), "{text}");
        }
        let cited = read(
            "theorem for all G : finite group\n  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]\n  by axiom cite(\"Kitaev 2003\")",
            "line_12",
        )
        .unwrap();
        assert_eq!(cited.name, "line_12");
        assert_eq!(
            cited.proof,
            ProofSource::Axiom {
                cite: "Kitaev 2003".to_string()
            }
        );
        let ext = read(
            "theorem topo_bdy:\n  for all G : finite group, F : fusion category, C : Topo, A : LagAlg in C\n  claim for all g, h ∈ G: S[S[S[S[F[g, h]]]]] = F[g, h]\n  by lean \"proofs/TopoBdy.lean\"",
            "fallback",
        )
        .unwrap();
        assert_eq!(ext.name, "topo_bdy");
        assert!(ext.params.iter().any(|p| p.kind == Kind::FusionCategory));
        assert!(ext.params.iter().any(|p| p.kind == Kind::Topo));
        assert!(
            ext.params
                .iter()
                .any(|p| p.kind == Kind::LagAlg("C".to_string()))
        );
        let translated = weyl_lean::translate::translate_claim(&ext, &ext.claims[0]).unwrap();
        let signature = translated.statement.signature();
        assert!(signature.contains("WeylLib.Topo.FusionCategory F"));
        assert!(signature.contains("WeylLib.Topo.ModularCategory C"));
        assert!(signature.contains("WeylLib.Topo.LagrangianAlgebra C"));
    }

    #[test]
    fn group_terms_and_scopes() {
        let scope = Scope {
            group: "G".to_string(),
            elements: vec!["g".to_string(), "h".to_string()],
            ..Scope::default()
        };
        let written = |text: &str| {
            let file = weyl_syntax::FileId(0);
            let source = format!("solve for a such that {text}\n");
            let parsed = weyl_syntax::parse(&source, file);
            let declared = weyl_hir::elaborate::declarations(&parsed.syntax(), file);
            declared
                .module
                .statements()
                .find_map(|(item, _)| match item {
                    Item::Solve(decl) => Some(decl.equations.clone()),
                    _ => None,
                })
                .expect("a solve statement")
        };
        assert_eq!(
            equation(&written("g h = h g")[0], &scope).unwrap(),
            Prop::GroupEq(
                GroupTerm::var("g").times(GroupTerm::var("h")),
                GroupTerm::var("h").times(GroupTerm::var("g"))
            )
        );
        let nested = &written("S[T[F[g⁻¹, (g h)⁻¹ 1]]] = Ω")[0];
        assert_eq!(
            term(&nested.lhs, &scope).unwrap().to_string(),
            "S[T[F[g⁻¹, (g h)⁻¹ 1]]]"
        );
        let unbound = equation(&written("S[F[g, k]] = F[g, h]")[0], &scope).unwrap_err();
        assert_eq!(unbound.unbound.as_deref(), Some("k"));
        assert!(equation(&written("F[g, h] = g")[0], &scope).is_err());
        let stray = &written("a = Ω")[0];
        assert_eq!(
            term(&stray.lhs, &scope).unwrap_err().unbound.as_deref(),
            Some("a")
        );
        let solving = Scope {
            unknowns: vec!["a".to_string()],
            ..scope.clone()
        };
        let equations = written("a a = a,  a Ω = Ω, S[a] = a and T[a] = a");
        assert_eq!(equations.len(), 4);
        assert_eq!(
            equation(&equations[1], &solving).unwrap(),
            Prop::Eq(Term::Unknown("a".into()).times(Term::Vacuum), Term::Vacuum)
        );
    }
}
