//! Theorem declarations.
//!
//! A theorem quantifies over kinds (`finite group`, `subgroup of G`, `abelian subgroup of
//! G`, `2-cocycle on H valued in U(1)`), never over concrete
//! values, and its claims are equalities between exact objects: group elements, ribbon
//! labels `F[g, h]`, and elements of the ribbon algebra.

use std::fmt;

/// What a theorem parameter ranges over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    FiniteGroup,
    /// A subgroup of the named group parameter.
    SubgroupOf(String),
    /// A subgroup of the named group parameter whose elements commute.
    AbelianSubgroupOf(String),
    /// A 2-cocycle on the named subgroup parameter with values in `U(1)`.
    Cocycle(String),
    /// A fusion category parameter (`fusion category`).
    FusionCategory,
    /// A modular tensor category / topological order parameter (`Topo`).
    Topo,
    /// A Lagrangian algebra in the named `Topo` / `FusionCategory` parameter (`LagAlg in 𝒞`).
    LagAlg(String),
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FiniteGroup => write!(f, "finite group"),
            Self::SubgroupOf(g) => write!(f, "subgroup of {g}"),
            Self::AbelianSubgroupOf(g) => write!(f, "abelian subgroup of {g}"),
            Self::Cocycle(h) => write!(f, "2-cocycle on {h} valued in U(1)"),
            Self::FusionCategory => write!(f, "fusion category"),
            Self::Topo => write!(f, "Topo"),
            Self::LagAlg(c) => write!(f, "LagAlg in {c}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub kind: Kind,
}

/// A term denoting a group element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupTerm {
    Var(String),
    One,
    Mul(Box<GroupTerm>, Box<GroupTerm>),
    Inv(Box<GroupTerm>),
}

impl GroupTerm {
    pub fn var(name: &str) -> Self {
        Self::Var(name.to_string())
    }

    pub fn times(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }

    pub fn inv(self) -> Self {
        Self::Inv(Box::new(self))
    }
}

/// The two sorts of ribbon terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    /// A basis label `F[g, h]`, on which `S` and `T` act as permutations.
    Label,
    /// An element of the algebra.
    Element,
}

/// A normalized sum of basis elements: `1/|N| Σ_{vars ∈ domain, …} F[g, h]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumTerm {
    /// The group or subgroup parameter whose order divides the sum, if any.
    pub inv_card: Option<String>,
    /// The summation variables with the parameter each ranges over.
    pub binders: Vec<(String, String)>,
    /// `alt_μ(a, b) = μ(a, b)/μ(b, a)` in front of the basis element: the cocycle
    /// parameter and its two arguments.
    pub alt: Option<(String, GroupTerm, GroupTerm)>,
    pub g: GroupTerm,
    pub h: GroupTerm,
}

/// A ribbon term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// A sum of basis elements written out.
    Sum(Box<SumTerm>),
    /// An unknown element, in the equations of a `solve` statement only.
    Unknown(String),
    /// The basis label `F[g, h]`.
    Label(GroupTerm, GroupTerm),
    /// `A_H`, the boundary element of a subgroup parameter.
    Boundary(String),
    /// The vacuum `Ω`.
    Vacuum,
    S(Box<Term>),
    T(Box<Term>),
    /// The product of two elements.
    Mul(Box<Term>, Box<Term>),
}

impl Term {
    pub fn label(g: GroupTerm, h: GroupTerm) -> Self {
        Self::Label(g, h)
    }

    pub fn boundary(subgroup: &str) -> Self {
        Self::Boundary(subgroup.to_string())
    }

    pub fn s(self) -> Self {
        Self::S(Box::new(self))
    }

    pub fn t(self) -> Self {
        Self::T(Box::new(self))
    }

    pub fn times(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }

    /// The sort of the term; an error if labels and elements are mixed.
    pub fn sort(&self) -> Result<Sort, String> {
        match self {
            Self::Label(..) => Ok(Sort::Label),
            Self::Boundary(_) | Self::Vacuum | Self::Sum(_) | Self::Unknown(_) => Ok(Sort::Element),
            Self::S(inner) | Self::T(inner) => inner.sort(),
            Self::Mul(a, b) => match (a.sort()?, b.sort()?) {
                (Sort::Element, Sort::Element) => Ok(Sort::Element),
                _ => Err(format!(
                    "`{self}` multiplies basis labels; only algebra elements have a product"
                )),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prop {
    GroupEq(GroupTerm, GroupTerm),
    Eq(Term, Term),
}

/// One claim: for all listed group elements, the hypotheses imply the conclusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub name: String,
    /// Universally quantified elements of the group.
    pub elements: Vec<String>,
    pub hypotheses: Vec<Prop>,
    pub conclusion: Prop,
}

/// The `by` clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofSource {
    /// `prove automatically within …`: proof search in the sandbox.
    Auto { minutes: u32 },
    /// `by axiom cite("…")`: an unproved assumption, recorded and propagated.
    Axiom { cite: String },
    /// `by lean "path/Foo.lean"`: an external handwritten Lean proof file audited by Lean.
    LeanFile { path: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Theorem {
    pub name: String,
    pub params: Vec<Param>,
    pub claims: Vec<Claim>,
    pub proof: ProofSource,
    /// `falsify on G ∈ {…}`: instance names.
    pub falsify: Vec<String>,
}

impl Theorem {
    /// The group parameter. Exactly one is supported.
    pub fn group(&self) -> Result<&str, String> {
        let groups: Vec<&str> = self
            .params
            .iter()
            .filter(|p| p.kind == Kind::FiniteGroup)
            .map(|p| p.name.as_str())
            .collect();
        match groups.as_slice() {
            [one] => Ok(one),
            _ => Err(format!(
                "theorem `{}` needs exactly one `finite group` parameter",
                self.name
            )),
        }
    }

    pub fn subgroups(&self) -> impl Iterator<Item = &str> {
        self.params.iter().filter_map(|p| match &p.kind {
            Kind::SubgroupOf(_) | Kind::AbelianSubgroupOf(_) => Some(p.name.as_str()),
            Kind::FiniteGroup
            | Kind::Cocycle(_)
            | Kind::FusionCategory
            | Kind::Topo
            | Kind::LagAlg(_) => None,
        })
    }

    /// Whether a subgroup parameter is declared abelian.
    pub fn is_abelian(&self, subgroup: &str) -> bool {
        self.params
            .iter()
            .any(|p| p.name == subgroup && matches!(p.kind, Kind::AbelianSubgroupOf(_)))
    }

    /// The cocycle parameters with the subgroup each lives on.
    pub fn cocycles(&self) -> impl Iterator<Item = (&str, &str)> {
        self.params.iter().filter_map(|p| match &p.kind {
            Kind::Cocycle(on) => Some((p.name.as_str(), on.as_str())),
            _ => None,
        })
    }

    /// Check that the declaration is well formed: names are bound, sorts agree.
    pub fn validate(&self) -> Result<(), String> {
        let group = self.group()?.to_string();
        for p in &self.params {
            match &p.kind {
                Kind::SubgroupOf(of) | Kind::AbelianSubgroupOf(of) if *of != group => {
                    return Err(format!(
                        "`{}` is a subgroup of `{of}`, which is not a parameter",
                        p.name
                    ));
                }
                // alt_μ is a bicharacter, and A_H^μ a sum over all pairs, for abelian H.
                Kind::Cocycle(on) if !self.is_abelian(on) => {
                    return Err(format!(
                        "`{}` is a 2-cocycle on `{on}`, which is not declared as an abelian subgroup",
                        p.name
                    ));
                }
                Kind::LagAlg(of)
                    if !self.params.iter().any(|q| {
                        q.name == *of && matches!(q.kind, Kind::Topo | Kind::FusionCategory)
                    }) =>
                {
                    return Err(format!(
                        "`{}` is a Lagrangian algebra in `{of}`, which is not a `Topo` or `fusion category` parameter",
                        p.name
                    ));
                }
                _ => {}
            }
        }
        if self.claims.is_empty() {
            return Err(format!("theorem `{}` claims nothing", self.name));
        }
        let subgroups: Vec<&str> = self.subgroups().collect();
        for claim in &self.claims {
            let check_group_in =
                |t: &GroupTerm, bound: &[(String, String)]| -> Result<(), String> {
                    let mut stack = vec![t];
                    while let Some(t) = stack.pop() {
                        match t {
                            GroupTerm::Var(v)
                                if !claim.elements.contains(v)
                                    && !bound.iter().any(|(b, _)| b == v) =>
                            {
                                return Err(format!(
                                    "claim `{}` uses the unbound element `{v}`",
                                    claim.name
                                ));
                            }
                            GroupTerm::Mul(a, b) => stack.extend([a.as_ref(), b.as_ref()]),
                            GroupTerm::Inv(a) => stack.push(a),
                            _ => {}
                        }
                    }
                    Ok(())
                };
            let check_group = |t: &GroupTerm| check_group_in(t, &[]);
            let check_term = |t: &Term| -> Result<Sort, String> {
                let mut stack = vec![t];
                while let Some(t) = stack.pop() {
                    match t {
                        Term::Label(g, h) => {
                            check_group(g)?;
                            check_group(h)?;
                        }
                        Term::Unknown(name) => {
                            return Err(format!(
                                "claim `{}` uses the unknown `{name}`; unknowns belong to `solve` statements",
                                claim.name
                            ));
                        }
                        Term::Sum(sum) => {
                            let known = |name: &String| {
                                *name == group || subgroups.contains(&name.as_str())
                            };
                            for name in sum
                                .inv_card
                                .iter()
                                .chain(sum.binders.iter().map(|(_, d)| d))
                            {
                                if !known(name) {
                                    return Err(format!(
                                        "claim `{}` sums over `{name}`, which is not a parameter",
                                        claim.name
                                    ));
                                }
                            }
                            let mut seen_binders: std::collections::HashSet<&str> =
                                Default::default();
                            for (v, _) in &sum.binders {
                                if !seen_binders.insert(v.as_str()) {
                                    return Err(format!(
                                        "claim `{}` has duplicate summation binder `{v}`",
                                        claim.name
                                    ));
                                }
                            }
                            check_group_in(&sum.g, &sum.binders)?;
                            check_group_in(&sum.h, &sum.binders)?;
                            if let Some((mu, a, b)) = &sum.alt {
                                let Some((_, on)) = self.cocycles().find(|(name, _)| name == mu)
                                else {
                                    return Err(format!(
                                        "claim `{}` uses `alt_{mu}`, and `{mu}` is not a cocycle",
                                        claim.name
                                    ));
                                };
                                // The arguments are summation variables over the cocycle's subgroup.
                                for arg in [a, b] {
                                    let over = match arg {
                                        GroupTerm::Var(v) => sum
                                            .binders
                                            .iter()
                                            .find(|(b, _)| b == v)
                                            .map(|(_, d)| d.as_str()),
                                        _ => None,
                                    };
                                    if over != Some(on) {
                                        return Err(format!(
                                            "claim `{}`: the arguments of `alt_{mu}` are summation variables over `{on}`",
                                            claim.name
                                        ));
                                    }
                                }
                            }
                        }
                        Term::Boundary(h) if !subgroups.contains(&h.as_str()) => {
                            return Err(format!(
                                "claim `{}` uses the unbound subgroup `{h}`",
                                claim.name
                            ));
                        }
                        Term::S(a) | Term::T(a) => stack.push(a),
                        Term::Mul(a, b) => stack.extend([a.as_ref(), b.as_ref()]),
                        _ => {}
                    }
                }
                t.sort()
            };
            for prop in claim.hypotheses.iter().chain([&claim.conclusion]) {
                match prop {
                    Prop::GroupEq(a, b) => {
                        check_group(a)?;
                        check_group(b)?;
                    }
                    Prop::Eq(a, b) => {
                        if check_term(a)? != check_term(b)? {
                            return Err(format!(
                                "claim `{}` equates a label with an algebra element",
                                claim.name
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// Rendering in the surface syntax of theorems.

impl fmt::Display for GroupTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => write!(f, "{v}"),
            Self::One => write!(f, "1"),
            Self::Mul(a, b) => {
                let paren = |t: &GroupTerm| matches!(t, GroupTerm::Mul(..));
                if paren(b) {
                    write!(f, "{a} ({b})")
                } else {
                    write!(f, "{a} {b}")
                }
            }
            Self::Inv(a) => match a.as_ref() {
                GroupTerm::Var(_) | GroupTerm::One => write!(f, "{a}⁻¹"),
                _ => write!(f, "({a})⁻¹"),
            },
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Label(g, h) => write!(f, "F[{g}, {h}]"),
            Self::Boundary(h) => write!(f, "A[{h}]"),
            Self::Unknown(name) => write!(f, "{name}"),
            Self::Sum(sum) => {
                if let Some(n) = &sum.inv_card {
                    write!(f, "1/|{n}| ")?;
                }
                // Consecutive variables over the same domain share a binder.
                let mut groups: Vec<(Vec<&str>, &str)> = Vec::new();
                for (v, d) in &sum.binders {
                    match groups.last_mut() {
                        Some((vars, domain)) if *domain == d.as_str() => vars.push(v),
                        _ => groups.push((vec![v], d)),
                    }
                }
                let binders: Vec<String> = groups
                    .iter()
                    .map(|(vars, d)| format!("{} ∈ {d}", vars.join(", ")))
                    .collect();
                write!(f, "Σ_{{{}}} ", binders.join(", "))?;
                if let Some((mu, a, b)) = &sum.alt {
                    write!(f, "alt_{mu}({a}, {b}) ")?;
                }
                write!(f, "F[{}, {}]", sum.g, sum.h)
            }
            Self::Vacuum => write!(f, "Ω"),
            Self::S(a) => write!(f, "S[{a}]"),
            Self::T(a) => write!(f, "T[{a}]"),
            Self::Mul(a, b) => write!(f, "{a} {b}"),
        }
    }
}

impl fmt::Display for Prop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GroupEq(a, b) => write!(f, "{a} = {b}"),
            Self::Eq(a, b) => write!(f, "{a} = {b}"),
        }
    }
}

impl fmt::Display for Theorem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "theorem {}:", self.name)?;
        let params: Vec<String> = self
            .params
            .iter()
            .map(|p| format!("{} : {}", p.name, p.kind))
            .collect();
        writeln!(f, "  for all {}", params.join(",  "))?;
        for claim in &self.claims {
            write!(f, "  claim  ")?;
            if !claim.elements.is_empty() {
                write!(
                    f,
                    "for all {} ∈ {}",
                    claim.elements.join(", "),
                    self.group().unwrap_or("G")
                )?;
                for h in &claim.hypotheses {
                    write!(f, " with {h}")?;
                }
                write!(f, ":  ")?;
            }
            writeln!(f, "{}", claim.conclusion)?;
        }
        match &self.proof {
            ProofSource::Auto { minutes } => {
                writeln!(f, "  prove automatically within {minutes} min")?
            }
            ProofSource::Axiom { cite } => writeln!(f, "  by axiom cite(\"{cite}\")")?,
            ProofSource::LeanFile { path } => writeln!(f, "  by lean \"{path}\"")?,
        }
        if !self.falsify.is_empty() {
            writeln!(
                f,
                "  falsify on {} ∈ {{{}}}",
                self.group().unwrap_or("G"),
                self.falsify.join(", ")
            )?;
        }
        Ok(())
    }
}
