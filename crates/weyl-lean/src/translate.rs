//! Translation of theorem declarations into Lean.
//!
//! The translation is **not trusted**. Its safeguard is the two-sided instance
//! comparison: [`instance_source`] writes the translated statement for a concrete group,
//! given to Lean by the Weyl kernel's own multiplication table, and asks Lean's kernel to
//! decide it; the answer must agree with the Weyl kernel's evaluation of the original
//! claim, case by case. Every translated statement also comes with a correspondence
//! table for human review.

use weyl_group::FinGroup;

use crate::eval::Case;
use crate::ir::{Claim, GroupTerm, Kind, Prop, Sort, SumTerm, Term, Theorem};

/// The `WeylLib` modules, in the order `WeylLib.lean` imports them. Their sources are
/// compiled in, so the declaration index below always matches the library this crate
/// was built with.
pub const LIBRARY_MODULES: &[(&str, &str)] = &[
    (
        "RibbonDefs",
        include_str!("../../../lean/WeylLib/RibbonDefs.lean"),
    ),
    ("Ribbon", include_str!("../../../lean/WeylLib/Ribbon.lean")),
    (
        "Modular",
        include_str!("../../../lean/WeylLib/Modular.lean"),
    ),
    (
        "Boundary",
        include_str!("../../../lean/WeylLib/Boundary.lean"),
    ),
    ("Gauge", include_str!("../../../lean/WeylLib/Gauge.lean")),
    (
        "Twisted",
        include_str!("../../../lean/WeylLib/Twisted.lean"),
    ),
    (
        "TwistedCenter",
        include_str!("../../../lean/WeylLib/TwistedCenter.lean"),
    ),
    (
        "TwistedFusion",
        include_str!("../../../lean/WeylLib/TwistedFusion.lean"),
    ),
    (
        "TwistedAction",
        include_str!("../../../lean/WeylLib/TwistedAction.lean"),
    ),
    (
        "TwistedMaschke",
        include_str!("../../../lean/WeylLib/TwistedMaschke.lean"),
    ),
    (
        "TwistedSimple",
        include_str!("../../../lean/WeylLib/TwistedSimple.lean"),
    ),
    (
        "TwistedDual",
        include_str!("../../../lean/WeylLib/TwistedDual.lean"),
    ),
    (
        "TwistedModular",
        include_str!("../../../lean/WeylLib/TwistedModular.lean"),
    ),
    (
        "StringNet",
        include_str!("../../../lean/WeylLib/StringNet.lean"),
    ),
    (
        "BoundaryLattice",
        include_str!("../../../lean/WeylLib/BoundaryLattice.lean"),
    ),
    (
        "Condensation",
        include_str!("../../../lean/WeylLib/Condensation.lean"),
    ),
    (
        "BoundaryRibbon",
        include_str!("../../../lean/WeylLib/BoundaryRibbon.lean"),
    ),
    (
        "BoundaryDisk",
        include_str!("../../../lean/WeylLib/BoundaryDisk.lean"),
    ),
    (
        "DoubleCoset",
        include_str!("../../../lean/WeylLib/DoubleCoset.lean"),
    ),
    (
        "Duality",
        include_str!("../../../lean/WeylLib/Duality.lean"),
    ),
    (
        "Metatheory",
        include_str!("../../../lean/WeylLib/Metatheory.lean"),
    ),
    ("Topo", include_str!("../../../lean/WeylLib/Topo.lean")),
    (
        "LocalSpectrum",
        include_str!("../../../lean/WeylLib/LocalSpectrum.lean"),
    ),
    ("Split", include_str!("../../../lean/WeylLib/Split.lean")),
    (
        "ModuleStructure",
        include_str!("../../../lean/WeylLib/ModuleStructure.lean"),
    ),
    (
        "LocalTensor",
        include_str!("../../../lean/WeylLib/LocalTensor.lean"),
    ),
    ("Vacuum", include_str!("../../../lean/WeylLib/Vacuum.lean")),
    (
        "ModelRules",
        include_str!("../../../lean/WeylLib/ModelRules.lean"),
    ),
    (
        "BoundaryAlgebra",
        include_str!("../../../lean/WeylLib/BoundaryAlgebra.lean"),
    ),
    (
        "DoubleRealization",
        include_str!("../../../lean/WeylLib/DoubleRealization.lean"),
    ),
    (
        "DoubleRegular",
        include_str!("../../../lean/WeylLib/DoubleRegular.lean"),
    ),
    (
        "DoubleBraiding",
        include_str!("../../../lean/WeylLib/DoubleBraiding.lean"),
    ),
    (
        "DoubleCategory",
        include_str!("../../../lean/WeylLib/DoubleCategory.lean"),
    ),
    (
        "DoubleAbelian",
        include_str!("../../../lean/WeylLib/DoubleAbelian.lean"),
    ),
    (
        "DoubleFusion",
        include_str!("../../../lean/WeylLib/DoubleFusion.lean"),
    ),
    (
        "RibbonCheck",
        include_str!("../../../lean/WeylLib/RibbonCheck.lean"),
    ),
    (
        "FusionBasis",
        include_str!("../../../lean/WeylLib/FusionBasis.lean"),
    ),
    (
        "DoubleSymbols",
        include_str!("../../../lean/WeylLib/DoubleSymbols.lean"),
    ),
    (
        "DoubleFiber",
        include_str!("../../../lean/WeylLib/DoubleFiber.lean"),
    ),
    (
        "DoubleBoundary",
        include_str!("../../../lean/WeylLib/DoubleBoundary.lean"),
    ),
    (
        "DoubleScalar",
        include_str!("../../../lean/WeylLib/DoubleScalar.lean"),
    ),
    (
        "DoubleLoop",
        include_str!("../../../lean/WeylLib/DoubleLoop.lean"),
    ),
    (
        "SchriefferWolff.Homological",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Homological.lean"),
    ),
    (
        "SchriefferWolff.BlockDiagonalization",
        include_str!("../../../lean/WeylLib/SchriefferWolff/BlockDiagonalization.lean"),
    ),
    (
        "SchriefferWolff.Generators",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Generators.lean"),
    ),
    (
        "SchriefferWolff.EffectiveHamiltonian",
        include_str!("../../../lean/WeylLib/SchriefferWolff/EffectiveHamiltonian.lean"),
    ),
    (
        "SchriefferWolff.Spectrum",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Spectrum.lean"),
    ),
    (
        "SchriefferWolff.Unitary",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Unitary.lean"),
    ),
    (
        "SchriefferWolff.Exponential",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Exponential.lean"),
    ),
    (
        "SchriefferWolff.Conservation",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Conservation.lean"),
    ),
    (
        "SchriefferWolff.PauliString",
        include_str!("../../../lean/WeylLib/SchriefferWolff/PauliString.lean"),
    ),
    (
        "SchriefferWolff.Stabilizer",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Stabilizer.lean"),
    ),
    (
        "SchriefferWolff.Words",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Words.lean"),
    ),
    (
        "SchriefferWolff.Connected",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Connected.lean"),
    ),
    (
        "SchriefferWolff.Trajectory",
        include_str!("../../../lean/WeylLib/SchriefferWolff/Trajectory.lean"),
    ),
    (
        "LinkedCluster.Weight",
        include_str!("../../../lean/WeylLib/LinkedCluster/Weight.lean"),
    ),
];

/// The fully qualified names a module declares (private ones excluded: they cannot be
/// named from outside). Only the commands the library uses are recognized.
fn declared_names(source: &str) -> Vec<String> {
    const MODIFIERS: [&str; 6] = [
        "protected",
        "noncomputable",
        "partial",
        "unsafe",
        "nonrec",
        "scoped",
    ];
    const DECLARATIONS: [&str; 9] = [
        "def",
        "theorem",
        "lemma",
        "abbrev",
        "structure",
        "class",
        "inductive",
        "opaque",
        "axiom",
    ];
    let mut scopes: Vec<Option<String>> = Vec::new();
    let mut names = Vec::new();
    for line in strip_comments(source).lines() {
        let mut words = line.split_whitespace().peekable();
        while words.peek().is_some_and(|w| w.starts_with("@[")) {
            // Attributes: skip to the word that closes them.
            while words.next().is_some_and(|w| !w.ends_with(']')) {}
        }
        let words: Vec<&str> = words.skip_while(|w| MODIFIERS.contains(w)).collect();
        match words.as_slice() {
            ["namespace", name, ..] => scopes.push(Some((*name).to_string())),
            ["section", ..] => scopes.push(None),
            ["end", ..] => {
                scopes.pop();
            }
            ["private", ..] => {}
            [keyword, name, ..]
                if DECLARATIONS.contains(keyword)
                    || matches!(words.as_slice(), ["instance", _, ":", ..]) =>
            {
                let name = name.trim_end_matches(|c: char| ":({[".contains(c));
                let mut qualified: Vec<&str> =
                    scopes.iter().flatten().map(String::as_str).collect();
                qualified.push(name);
                names.push(qualified.join("."));
            }
            _ => {}
        }
    }
    names
}

/// `source` without its (nested) block comments and line comments, keeping line breaks.
fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut depth = 0usize;
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('-')) => {
                chars.next();
                depth += 1;
            }
            ('-', Some('/')) if depth > 0 => {
                chars.next();
                depth -= 1;
            }
            ('-', Some('-')) if depth == 0 => {
                while chars.peek().is_some_and(|&c| c != '\n') {
                    chars.next();
                }
            }
            ('\n', _) => out.push('\n'),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// Every dotted suffix of every declared name, with the modules that declare it: a
/// reference such as `Ribbon.boundary_S`, `WeylLib.Ribbon.boundary_S` or (after
/// `open`) `boundary_S` is one of these suffixes.
fn library_index() -> &'static std::collections::HashMap<String, Vec<&'static str>> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<String, Vec<&'static str>>> =
        std::sync::OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index: std::collections::HashMap<String, Vec<&'static str>> = Default::default();
        for &(module, source) in LIBRARY_MODULES {
            for name in declared_names(source) {
                let parts: Vec<&str> = name.split('.').collect();
                for start in 0..parts.len() {
                    let modules = index.entry(parts[start..].join(".")).or_default();
                    if !modules.contains(&module) {
                        modules.push(module);
                    }
                }
            }
        }
        index
    })
}

/// The import header for a generated statement or proof: every library module that
/// declares a name the text refers to, so the file elaborates on its own. A suffix
/// shared by several modules imports all of them, which can only widen the environment
/// towards the whole library; with no reference at all, the base module `Ribbon`.
pub fn header(text: &str) -> String {
    let index = library_index();
    let mut modules = std::collections::BTreeSet::new();
    let is_ident = |c: char| c.is_alphanumeric() || "_'!?.".contains(c);
    for token in text.split(|c: char| !is_ident(c)) {
        let parts: Vec<&str> = token.split('.').filter(|p| !p.is_empty()).collect();
        match parts.last().copied() {
            Some("TwistedDouble") => {
                modules.insert("TwistedModular");
            }
            Some("DoubleRep") => {
                modules.insert("DoubleFusion");
            }
            _ => {}
        }
        let mut matched = false;
        for start in 0..parts.len() {
            if let Some(found) = index.get(&parts[start..].join(".")) {
                modules.extend(found.iter().copied());
                matched = true;
            }
        }
        // A fully or partially qualified constructor or projection (e.g.
        // `WeylLib.Metatheory.Parity.even`) ends with a member name not indexed as a
        // top-level declaration; look up its parent type/namespace suffix as well.
        if !matched && parts.len() >= 2 {
            let parent = &parts[..parts.len() - 1];
            for start in 0..parent.len() {
                if let Some(found) = index.get(&parent[start..].join(".")) {
                    modules.extend(found.iter().copied());
                }
            }
        }
    }
    // Pull in the full `Ribbon` tactic/group bundle only when the text actually uses those
    // tactics or concrete group types; otherwise stay on the lightweight `RibbonDefs`.
    const HEAVY_RIBBON_TOKENS: [&str; 12] = [
        "ring",
        "ring_nf",
        "field_simp",
        "linear_combination",
        "abel",
        "group",
        "ZMod",
        "DihedralGroup",
        "QuaternionGroup",
        "Equiv.Perm",
        "deriving",
        "Fintype",
    ];
    let needs_heavy_ribbon = text
        .split(|c: char| !is_ident(c))
        .any(|tok| HEAVY_RIBBON_TOKENS.contains(&tok));
    if needs_heavy_ribbon {
        modules.insert("Ribbon");
    }
    if modules.is_empty() {
        modules.insert("RibbonDefs");
    }
    // `Ribbon` already re-exports `RibbonDefs`, so avoid redundant imports.
    if modules.contains("Ribbon") {
        modules.remove("RibbonDefs");
    }
    let mut out: String = LIBRARY_MODULES
        .iter()
        .filter(|(m, _)| modules.contains(m))
        .map(|(m, _)| format!("import WeylLib.{m}\n"))
        .collect();
    out.push_str("open WeylLib\n\n");
    out
}

/// A Lean theorem statement without its proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanStatement {
    pub name: String,
    pub binders: String,
    pub prop: String,
}

impl LeanStatement {
    /// `theorem name binders : prop`.
    pub fn signature(&self) -> String {
        format!(
            "theorem {} {} :\n    {}",
            self.name, self.binders, self.prop
        )
    }
}

/// A translated claim with its correspondence table (Weyl text, Lean text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translation {
    pub statement: LeanStatement,
    pub table: Vec<(String, String)>,
}

fn group_term(t: &GroupTerm) -> String {
    match t {
        GroupTerm::Var(v) => v.clone(),
        GroupTerm::One => "1".to_string(),
        GroupTerm::Mul(a, b) => format!("({} * {})", group_term(a), group_term(b)),
        GroupTerm::Inv(a) => format!("({})⁻¹", group_term(a)),
    }
}

/// How the parameters appear in the Lean text.
struct Names<'a> {
    /// The group parameter as the theorem names it.
    declared_group: &'a str,
    /// The Lean type standing for it.
    group: &'a str,
    field: &'a str,
    subgroup: &'a dyn Fn(&str) -> String,
    /// The Lean function standing for a cocycle parameter, with values in the units of
    /// the field.
    cocycle: &'a dyn Fn(&str) -> String,
}

/// `alt_μ` as a function into the field: `μ(g, h)/μ(h, g)`.
fn alt_function(mu: &str, names: &Names<'_>) -> String {
    let mu = (names.cocycle)(mu);
    format!(
        "(fun g h => (({mu} g h / {mu} h g : {0}ˣ) : {0}))",
        names.field
    )
}

/// `1/|H| Σ_{h₁, h₂ ∈ H} alt_μ(h₁, h₂) F[h₁, h₂]`: the subgroup and the cocycle, if the
/// sum has this form. The library calls it `Ribbon.twisted`.
fn twisted(sum: &SumTerm) -> Option<(&str, &str)> {
    let (mu, GroupTerm::Var(x), GroupTerm::Var(y)) = sum.alt.as_ref()? else {
        return None;
    };
    match sum.binders.as_slice() {
        [(a, d1), (b, d2)] if d1 == d2 && sum.inv_card.as_ref() == Some(d1) && a != b => {
            let straight = sum.g == GroupTerm::Var(a.clone())
                && sum.h == GroupTerm::Var(b.clone())
                && x == a
                && y == b;
            straight.then_some((d1.as_str(), mu.as_str()))
        }
        _ => None,
    }
}

/// The library element a written-out sum denotes, when it is one of the two the library
/// knows: `1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]` is `A_H`, and `1/|G| Σ_{h ∈ G} F[1, h]` is `Ω`.
/// This is part of the (untrusted) translation: the Weyl kernel evaluates the sum as
/// written, and the two-sided instance check compares the two.
pub fn recognize(sum: &SumTerm, group: &str) -> Option<Term> {
    fn var(t: &GroupTerm) -> Option<&str> {
        match t {
            GroupTerm::Var(v) => Some(v.as_str()),
            _ => None,
        }
    }
    if sum.alt.is_some() {
        return None;
    }
    match sum.binders.as_slice() {
        [(a, d1), (b, d2)]
            if d1 == d2 && sum.inv_card.as_ref() == Some(d1) && d1 != group && a != b =>
        {
            let (g, h) = (var(&sum.g)?, var(&sum.h)?);
            ((g == a && h == b) || (g == b && h == a)).then(|| Term::Boundary(d1.clone()))
        }
        [(a, d)] if d == group && sum.inv_card.as_deref() == Some(group) => {
            (sum.g == GroupTerm::One && var(&sum.h) == Some(a.as_str())).then_some(Term::Vacuum)
        }
        _ => None,
    }
}

/// A sum the library has no name for, as a function on labels.
fn generic_sum(sum: &SumTerm, names: &Names<'_>) -> String {
    let card = |name: &str| {
        if name == names.declared_group {
            format!("(Fintype.card {} : {})⁻¹", names.group, names.field)
        } else {
            format!(
                "(Fintype.card {} : {})⁻¹",
                (names.subgroup)(name),
                names.field
            )
        }
    };
    let mut coefficient = sum
        .inv_card
        .as_deref()
        .map_or_else(|| format!("(1 : {})", names.field), card);
    if let Some((mu, a, b)) = &sum.alt {
        coefficient = format!(
            "{} {} {} * {coefficient}",
            alt_function(mu, names),
            group_term(a),
            group_term(b)
        );
    }
    let mut conditions: Vec<String> = sum
        .binders
        .iter()
        .filter(|(_, d)| d != names.declared_group)
        .map(|(v, d)| format!("{v} ∈ {}", (names.subgroup)(d)))
        .collect();
    fn collect_group_vars(t: &GroupTerm, out: &mut std::collections::HashSet<String>) {
        match t {
            GroupTerm::One => {}
            GroupTerm::Var(v) => {
                out.insert(v.clone());
            }
            GroupTerm::Inv(a) => collect_group_vars(a, out),
            GroupTerm::Mul(a, b) => {
                collect_group_vars(a, out);
                collect_group_vars(b, out);
            }
        }
    }
    let mut used_vars: std::collections::HashSet<String> =
        sum.binders.iter().map(|(v, _)| v.clone()).collect();
    for (_, domain) in &sum.binders {
        used_vars.insert(domain.clone());
        used_vars.insert((names.subgroup)(domain));
    }
    if let Some(inv) = &sum.inv_card {
        used_vars.insert(inv.clone());
        used_vars.insert((names.subgroup)(inv));
    }
    used_vars.insert(names.declared_group.to_string());
    used_vars.insert(names.group.to_string());
    collect_group_vars(&sum.g, &mut used_vars);
    collect_group_vars(&sum.h, &mut used_vars);
    if let Some((mu, a, b)) = &sum.alt {
        used_vars.insert(mu.clone());
        collect_group_vars(a, &mut used_vars);
        collect_group_vars(b, &mut used_vars);
    }
    let mut label_var = "p".to_string();
    let mut suffix = 0usize;
    while used_vars.contains(&label_var) {
        label_var = format!("p_{suffix}");
        suffix += 1;
    }
    conditions.push(format!(
        "{label_var} = ({}, {})",
        group_term(&sum.g),
        group_term(&sum.h)
    ));
    let mut out = format!("(fun {label_var} : {0} × {0} => ", names.group);
    for (v, _) in &sum.binders {
        out.push_str(&format!("∑ {v} : {}, ", names.group));
    }
    out.push_str(&format!(
        "if {} then {coefficient} else 0)",
        conditions.join(" ∧ ")
    ));
    out
}

fn term(t: &Term, names: &Names<'_>) -> String {
    let label = t.sort() == Ok(Sort::Label);
    match t {
        Term::Sum(sum) => match (twisted(sum), recognize(sum, names.declared_group)) {
            (Some((subgroup, mu)), _) => format!(
                "(Ribbon.twisted (k := {}) {} {})",
                names.field,
                (names.subgroup)(subgroup),
                alt_function(mu, names)
            ),
            (None, Some(known)) => term(&known, names),
            (None, None) => generic_sum(sum, names),
        },
        Term::Unknown(name) => name.clone(),
        Term::Ground(a) => format!("(Ribbon.Loop.ground {})", term(a, names)),
        Term::Label(g, h) => format!(
            "(({}, {}) : {} × {})",
            group_term(g),
            group_term(h),
            names.group,
            names.group
        ),
        Term::Boundary(h) => format!(
            "(Ribbon.boundary (k := {}) {})",
            names.field,
            (names.subgroup)(h)
        ),
        Term::Vacuum => format!("(Ribbon.vacuum : Ribbon {} {})", names.group, names.field),
        Term::S(a) if label => format!("(labelS {})", term(a, names)),
        Term::T(a) if label => format!("(labelT {})", term(a, names)),
        Term::S(a) => format!("(Ribbon.S {})", term(a, names)),
        Term::T(a) => format!("(Ribbon.T {})", term(a, names)),
        Term::Mul(a, b) => format!("(Ribbon.mul {} {})", term(a, names), term(b, names)),
    }
}

fn prop(p: &Prop, names: &Names<'_>) -> String {
    match p {
        Prop::GroupEq(a, b) => format!("{} = {}", group_term(a), group_term(b)),
        Prop::Eq(a, b) => format!("{} = {}", term(a, names), term(b, names)),
    }
}

fn uses_algebra(claim: &Claim) -> bool {
    claim
        .hypotheses
        .iter()
        .chain([&claim.conclusion])
        .any(|p| matches!(p, Prop::Eq(a, _) if a.sort() == Ok(Sort::Element)))
}

/// The Lean identifier of a claim.
pub fn lean_name(theorem: &Theorem, claim: &Claim) -> String {
    format!("{}_{}", theorem.name, claim.name)
}

/// The general statement of a claim: for every group, coefficient field and subgroup.
pub fn translate_claim(theorem: &Theorem, claim: &Claim) -> Result<Translation, String> {
    theorem.validate()?;
    let group = theorem.group()?;
    let algebra = uses_algebra(claim);
    let mut table = Vec::new();
    let mut binders = format!("{{{group} : Type*}} [Group {group}]");
    table.push((
        format!("{group} : finite group"),
        format!("{group} : Type*, [Group {group}]"),
    ));
    if algebra {
        binders.push_str(&format!(
            " [Fintype {group}] [DecidableEq {group}] {{k : Type*}} [Field k] [CharZero k]"
        ));
        table.push((
            format!("Ribbon({group}), coefficients exact"),
            format!("Ribbon {group} k, [Fintype {group}], k any field of characteristic 0"),
        ));
    } else {
        table.push((
            format!("{group} finite"),
            "(not used: the statement holds for every group)".to_string(),
        ));
    }
    let props = || claim.hypotheses.iter().chain([&claim.conclusion]);
    for p in &theorem.params {
        match &p.kind {
            Kind::SubgroupOf(of) | Kind::AbelianSubgroupOf(of) => {
                // A subgroup is used by a term or by a cocycle that is used.
                let through_cocycle = theorem
                    .cocycles()
                    .any(|(mu, on)| on == p.name && props().any(|q| mentions_cocycle(q, mu)));
                if !props().any(|q| mentions(q, &p.name)) && !through_cocycle {
                    continue;
                }
                binders.push_str(&format!(
                    " ({0} : Subgroup {of}) [DecidablePred (· ∈ {0})] [Fintype {0}]",
                    p.name
                ));
                table.push((
                    format!("{} : subgroup of {of}", p.name),
                    format!("{} : Subgroup {of}", p.name),
                ));
                if matches!(p.kind, Kind::AbelianSubgroupOf(_)) {
                    let lean = format!("∀ a ∈ {0}, ∀ b ∈ {0}, a * b = b * a", p.name);
                    binders.push_str(&format!(" (comm{} : {lean})", p.name));
                    table.push((format!("{} abelian", p.name), lean));
                }
            }
            Kind::Cocycle(on) => {
                if !props().any(|q| mentions_cocycle(q, &p.name)) {
                    continue;
                }
                let mu = &p.name;
                let lean = format!(
                    "∀ a ∈ {on}, ∀ b ∈ {on}, ∀ c ∈ {on}, {mu} a b * {mu} (a * b) c = {mu} b c * {mu} a (b * c)"
                );
                binders.push_str(&format!(
                    " ({mu} : {group} → {group} → kˣ) (cocycle{mu} : {lean})"
                ));
                table.push((
                    format!("{mu} : 2-cocycle on {on} valued in U(1)"),
                    format!("{mu} : {group} → {group} → kˣ with {lean}"),
                ));
            }
            Kind::FusionCategory => {
                let mut binder = format!("({0} : Type*) [WeylLib.Topo.FusionCategory {0}]", p.name);
                if theorem
                    .params
                    .iter()
                    .any(|q| matches!(&q.kind, Kind::LagAlg(c) if c == &p.name))
                {
                    binder.push_str(&format!(" [CategoryTheory.BraidedCategory {}]", p.name));
                }
                binders.push(' ');
                binders.push_str(&binder);
                table.push((format!("{} : fusion category", p.name), binder));
            }
            Kind::Topo => {
                binders.push_str(&format!(
                    " ({0} : Type*) [WeylLib.Topo.ModularCategory {0}]",
                    p.name
                ));
                table.push((
                    format!("{} : Topo", p.name),
                    format!("({0} : Type*) [WeylLib.Topo.ModularCategory {0}]", p.name),
                ));
            }
            Kind::LagAlg(of) => {
                binders.push_str(&format!(
                    " ({0} : WeylLib.Topo.LagrangianAlgebra {of})",
                    p.name
                ));
                table.push((
                    format!("{} : LagAlg in {of}", p.name),
                    format!("({0} : WeylLib.Topo.LagrangianAlgebra {of})", p.name),
                ));
            }
            Kind::FiniteGroup => {}
        }
    }
    if !claim.elements.is_empty() {
        binders.push_str(&format!(" ({} : {group})", claim.elements.join(" ")));
        table.push((
            format!("for all {} ∈ {group}", claim.elements.join(", ")),
            format!("({} : {group})", claim.elements.join(" ")),
        ));
    }
    let subgroup = |name: &str| name.to_string();
    let names = Names {
        declared_group: group,
        group,
        field: "k",
        subgroup: &subgroup,
        cocycle: &subgroup,
    };
    for (i, h) in claim.hypotheses.iter().enumerate() {
        let lean = prop(h, &names);
        binders.push_str(&format!(" (hyp{i} : {lean})"));
        table.push((format!("with {h}"), format!("hyp{i} : {lean}")));
    }
    let conclusion = prop(&claim.conclusion, &names);
    table.push((claim.conclusion.to_string(), conclusion.clone()));
    Ok(Translation {
        statement: LeanStatement {
            name: lean_name(theorem, claim),
            binders,
            prop: conclusion,
        },
        table,
    })
}

fn mentions_cocycle(p: &Prop, mu: &str) -> bool {
    fn in_term(t: &Term, mu: &str) -> bool {
        match t {
            Term::Sum(sum) => sum.alt.as_ref().is_some_and(|(name, _, _)| name == mu),
            Term::S(a) | Term::T(a) | Term::Ground(a) => in_term(a, mu),
            Term::Mul(a, b) => in_term(a, mu) || in_term(b, mu),
            Term::Label(..) | Term::Vacuum | Term::Boundary(_) | Term::Unknown(_) => false,
        }
    }
    match p {
        Prop::Eq(a, b) => in_term(a, mu) || in_term(b, mu),
        Prop::GroupEq(..) => false,
    }
}

fn mentions(p: &Prop, subgroup: &str) -> bool {
    fn in_term(t: &Term, name: &str) -> bool {
        match t {
            Term::Boundary(h) => h == name,
            Term::Sum(sum) => {
                sum.inv_card.as_deref() == Some(name) || sum.binders.iter().any(|(_, d)| d == name)
            }
            Term::Unknown(_) => false,
            Term::S(a) | Term::T(a) | Term::Ground(a) => in_term(a, name),
            Term::Mul(a, b) => in_term(a, name) || in_term(b, name),
            Term::Label(..) | Term::Vacuum => false,
        }
    }
    match p {
        Prop::Eq(a, b) => in_term(a, subgroup) || in_term(b, subgroup),
        Prop::GroupEq(..) => false,
    }
}

/// The Lean definition of a finite group by its multiplication table: a type `Elem`
/// whose element `⟨i⟩` is element `i` of the Weyl kernel's group.
pub fn group_source(group: &FinGroup) -> String {
    let n = group.order;
    let row = |a: u32| {
        let cells: Vec<String> = (0..n).map(|b| group.multiply(a, b).to_string()).collect();
        format!("![{}]", cells.join(", "))
    };
    let rows: Vec<String> = (0..n).map(row).collect();
    let inverses: Vec<String> = (0..n).map(|a| group.inverse(a).to_string()).collect();
    format!(
        "/-- {name}, by the multiplication table of the Weyl kernel. -/\n\
         def mulTable : Fin {n} → Fin {n} → Fin {n} :=\n  ![{rows}]\n\n\
         def invTable : Fin {n} → Fin {n} := ![{inverses}]\n\n\
         structure Elem where\n  val : Fin {n}\nderiving DecidableEq, Fintype\n\n\
         instance : Group Elem where\n  mul a b := ⟨mulTable a.val b.val⟩\n  one := ⟨0⟩\n  \
         inv a := ⟨invTable a.val⟩\n  mul_assoc := by decide +kernel\n  one_mul := by decide +kernel\n  \
         mul_one := by decide +kernel\n  inv_mul_cancel := by decide +kernel\n",
        name = group.name,
        rows = rows.join(",\n    "),
        inverses = inverses.join(", "),
    )
}

fn phase_order(case: &Case) -> Option<u64> {
    [2, 4, 6].into_iter().find(|order| {
        case.cocycles.iter().all(|(_, c)| {
            c.den > 0
                && c.values
                    .iter()
                    .all(|&v| (u64::from(v) * order).is_multiple_of(u64::from(c.den)))
        })
    })
}

/// `sub{i}`: the subgroup of the group of order `order` with the given sorted elements,
/// defined by its membership table. A table of Booleans keeps membership a one-step
/// computation for Lean.
pub fn subgroup_source(i: usize, order: u32, elements: &[u32]) -> String {
    let table: Vec<&str> = (0..order)
        .map(|g| {
            if elements.binary_search(&g).is_ok() {
                "true"
            } else {
                "false"
            }
        })
        .collect();
    format!(
        "\n/-- The subgroup with elements {elements:?}. -/\n\
         def inSub{i} : Fin {order} → Bool := ![{table}]\n\n\
         def sub{i} : Subgroup Elem where\n  carrier := {{x | inSub{i} x.val = true}}\n  \
         mul_mem' := by decide +kernel\n  one_mem' := by decide +kernel\n  inv_mem' := by decide +kernel\n\n\
         instance : DecidablePred (· ∈ sub{i}) :=\n  fun x => inferInstanceAs (Decidable (inSub{i} x.val = true))\n",
        table = table.join(", "),
    )
}

/// A Lean file that decides the translated claim on `group`, one theorem per case, each
/// asserting what the Weyl kernel found: the statement where the case holds, its negation
/// where it fails. Returns the source and the names of the theorems in it.
pub fn instance_source(
    theorem: &Theorem,
    claim: &Claim,
    group: &FinGroup,
    cases: &[Case],
) -> Result<(String, Vec<String>), String> {
    theorem.validate()?;
    let mut out = String::from("namespace WeylInstance\n\n");
    out.push_str(&group_source(group));
    // Every distinct subgroup that occurs, defined once.
    let mut defined: Vec<Vec<u32>> = Vec::new();
    for case in cases {
        for (_, elements) in &case.subgroups {
            if defined.contains(elements) {
                continue;
            }
            let i = defined.len();
            out.push_str(&subgroup_source(i, group.order, elements));
            defined.push(elements.clone());
        }
    }
    let mut imports = String::new();
    let orders = cases
        .iter()
        .map(phase_order)
        .collect::<Option<std::collections::BTreeSet<_>>>()
        .ok_or_else(|| {
            format!(
                "{} on {} requires cocycle phases outside the rational and quadratic fields",
                claim.name, group.name
            )
        })?;
    if theorem.cocycles().next().is_some() {
        out.push_str("\nset_option maxRecDepth 8192\nset_option maxHeartbeats 8000000\n");
    }
    if orders.iter().any(|&n| n > 2) {
        imports.push_str(
            "import Mathlib.Algebra.QuadraticAlgebra.Basic\nimport Mathlib.Tactic.Linarith\n",
        );
        for n in orders.iter().copied().filter(|&n| n > 2) {
            let b = if n == 4 { 0 } else { 1 };
            out.push_str(&format!(
                r#"
abbrev Phase{n} := QuadraticAlgebra ℚ (-1) {b}
local instance : Fact (∀ r : ℚ, r ^ 2 ≠ -1 + {b} * r) :=
  ⟨by intro r bad; nlinarith [sq_nonneg (2*r - {b})]⟩
def root{n} : Phase{n}ˣ :=
  ⟨⟨0,1⟩,⟨{b},-1⟩,by decide +kernel,by decide +kernel⟩
"#
            ));
        }
    }
    let field = |order| match order {
        4 => "Phase4",
        6 => "Phase6",
        _ => "ℚ",
    };
    let mut tables = Vec::new();
    let phase_table = |case: &Case, name: &str| -> Option<(u64, Vec<u64>)> {
        let order = phase_order(case)?;
        let (_, cocycle) = case.cocycles.iter().find(|(n, _)| n == name)?;
        let (_, on) = theorem.cocycles().find(|(n, _)| *n == name)?;
        let elements = &case.subgroups.iter().find(|(n, _)| n == on)?.1;
        let n = group.order as usize;
        let mut table = vec![0; n * n];
        for (i, a) in elements.iter().enumerate() {
            for (j, b) in elements.iter().enumerate() {
                let den = u64::from(cocycle.den);
                table[*a as usize * n + *b as usize] =
                    (u64::from(cocycle.value(i as u32, j as u32)) % den) * order / den;
            }
        }
        Some((order, table))
    };
    for case in cases {
        for (name, _) in &case.cocycles {
            let table = phase_table(case, name).ok_or("a cocycle without its subgroup")?;
            if tables.contains(&table) {
                continue;
            }
            let (i, n) = (tables.len(), group.order as usize);
            let order = table.0;
            let entries = table
                .1
                .iter()
                .map(|&k| match k {
                    0 => "1".to_owned(),
                    x if 2 * x == order => "(-1)".to_owned(),
                    1 => format!("root{order}"),
                    x => format!("root{order}^{x}"),
                })
                .collect::<Vec<_>>()
                .join(",");
            use std::fmt::Write;
            writeln!(out, "\ndef phase{i} : Array {}ˣ := #[{entries}]\ndef mu{i} (x y : Elem) := phase{i}[x.val.val * {n} + y.val.val]!",field(order)).unwrap();
            tables.push(table);
        }
    }
    let mut names = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let subgroup = |name: &str| {
            let elements = &case
                .subgroups
                .iter()
                .find(|(n, _)| n == name)
                .expect("validated: bound")
                .1;
            format!(
                "sub{}",
                defined
                    .iter()
                    .position(|d| d == elements)
                    .expect("defined above")
            )
        };
        let cocycle = |name: &str| {
            let table = phase_table(case, name).expect("checked above");
            format!(
                "mu{}",
                tables
                    .iter()
                    .position(|t| *t == table)
                    .expect("defined above")
            )
        };
        let lean = Names {
            declared_group: theorem.group()?,
            group: "Elem",
            field: field(phase_order(case).expect("checked above")),
            subgroup: &subgroup,
            cocycle: &cocycle,
        };
        let mut statement = String::new();
        if !claim.elements.is_empty() {
            statement.push_str(&format!("∀ {} : Elem, ", claim.elements.join(" ")));
        }
        for h in &claim.hypotheses {
            statement.push_str(&format!("{} → ", prop(h, &lean)));
        }
        statement.push_str(&prop(&claim.conclusion, &lean));
        let name = format!("case{i}");
        let asserted = if case.holds {
            statement
        } else {
            format!("¬ ({statement})")
        };
        out.push_str(&format!(
            "\ntheorem {name} :\n    {asserted} := by\n  decide +kernel\n"
        ));
        names.push(format!("WeylInstance.{name}"));
    }
    out.push_str("\nend WeylInstance\n");
    Ok((imports + &header(&out) + &out, names))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_modules_are_the_modules_the_library_imports() {
        let root = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lean/WeylLib.lean"),
        )
        .unwrap();
        let imported: Vec<&str> = root
            .lines()
            .filter_map(|l| l.strip_prefix("import WeylLib."))
            .map(str::trim)
            .collect();
        let listed: Vec<&str> = LIBRARY_MODULES.iter().map(|(m, _)| *m).collect();
        assert_eq!(imported, listed);
    }

    #[test]
    fn header_imports_every_module_a_text_refers_to() {
        let imports = |text: &str| -> Vec<String> {
            header(text)
                .lines()
                .filter_map(|l| l.strip_prefix("import WeylLib."))
                .map(String::from)
                .collect()
        };
        assert_eq!(imports("(x : Nat) = x"), ["RibbonDefs"]);
        assert_eq!(imports("exact WeylLib.Ribbon.boundary_S H"), ["Boundary"]);
        assert_eq!(imports("exact Ribbon.ST_cubed h"), ["Modular"]);
        assert_eq!(imports("rw [conjCount]"), ["Duality"]);
        assert_eq!(imports("Cohomology.IsThreeCocycle ω"), ["Twisted"]);
        for (ty, module) in [
            ("Cohomology.TwistedDouble ω", "TwistedModular"),
            ("Topo.DoubleRep G", "DoubleFusion"),
        ] {
            let goal = format!("WeylLib.Topo.ModularCategory (WeylLib.{ty})");
            assert!(imports(&goal).iter().any(|name| name == module));
        }
        assert_eq!(imports("exact Sectors.card_sectors K"), ["DoubleCoset"]);
        assert_eq!(
            imports("(L : Gauge.Lattice) (Ribbon.S x)"),
            ["RibbonDefs", "Gauge"]
        );
        // Heavy tactic / concrete-group snippets still pull in the full `Ribbon` bundle.
        assert_eq!(imports("by ring"), ["Ribbon"]);
        assert_eq!(imports("exact exact_noninterference"), ["Metatheory"]);
        assert_eq!(
            imports("WeylLib.Metatheory.Parity.even = WeylLib.Metatheory.Parity.even"),
            ["Metatheory"]
        );
        // Private declarations cannot be named, so they select nothing.
        assert_eq!(imports("slant_add"), ["RibbonDefs"]);
    }
}
