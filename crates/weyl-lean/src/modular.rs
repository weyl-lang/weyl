mod characters;
mod chiral;
mod double_algebra;
mod double_lift;
mod double_trace;
mod obstruction;
mod phase;
mod pointed;
mod provenance;
mod report;
mod residue;
mod restriction;
mod twisted_boundary;

use crate::lean::{LeanProject, decide};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use weyl_num::{Cyclotomic, Rational, cyclotomic_polynomial};
use weyl_topo::condensation::{CyclicCoordinates, ModularCategory, ModularClaim};
use weyl_topo::modular::{ModularData, verlinde_projection};

/// Extra conclusions established by a categorical construction. Base modular
/// identities alone do not supply any of these witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fact {
    Traces,
    Algebra,
    Modules,
    Branching,
    Lift,
    Transport,
    Obstruction,
    Restriction,
}

/// An independent Lean file. Each fact refers to an index in the original
/// claim list and is usable only after every named declaration passes audit.
pub struct Certificate {
    pub source: String,
    pub names: Vec<String>,
    pub facts: Vec<(usize, Fact)>,
}

impl Certificate {
    fn record(&self, facts: &mut [BTreeSet<Fact>]) -> Result<(), Failure> {
        for &(index, fact) in &self.facts {
            let row = facts.get_mut(index).ok_or_else(|| {
                Failure::NotRun("categorical certificate has no matching claim".into())
            })?;
            row.insert(fact);
        }
        Ok(())
    }
}

fn array(items: impl IntoIterator<Item = String>) -> String {
    format!("#[{}]", items.into_iter().collect::<Vec<_>>().join(","))
}

/// A cyclotomic integer of `ℚ(ζₙ)` as its coefficients. They do not show the field, so a
/// value of another one must not get this far.
pub(crate) fn entry(n: u32, scaled: &Cyclotomic) -> Result<String, String> {
    if scaled.order() != n {
        return Err(format!(
            "an entry of ℚ(ζ_{}) in tables over ℚ(ζ_{n})",
            scaled.order()
        ));
    }
    if !scaled.coeffs().iter().all(Rational::is_integer) {
        return Err("nonintegral scaled modular entry".into());
    }
    Ok(crate::ribbon::value(scaled))
}

/// A positive common denominator and the integer coefficients of the numerator.
pub(crate) fn fraction(n: u32, x: &Cyclotomic) -> Result<(Rational, String), String> {
    let den = x
        .coeffs()
        .iter()
        .fold(Rational::one(), |g, q| g.gcd(q))
        .inv()
        .map_err(|e| e.to_string())?;
    let num = entry(n, &x.scale(&den))?;
    Ok((den, num))
}

/// Check abstract modular relations without assuming a character presentation.
pub fn check(data: ModularData<'_>, vectors: &[Vec<u32>]) -> Result<(), String> {
    let (mut source, mut names) = Table::modular_source(data)?;
    for (i, v) in vectors.iter().enumerate() {
        decide(
            &mut source,
            &mut names,
            format!("modularBoundary{i}"),
            &format!("table.boundary #{v:?}"),
        );
    }
    LeanProject::discover().certify(&source, &names)
}

/// Also require the character presentation of this specific group double.
pub fn check_double(double: &weyl_topo::QuantumDouble) -> Result<(), String> {
    let (source, names) = double_source(double, &[], &[])?;
    LeanProject::discover().certify(&source, &names)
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
    let (source, names) = double_source(double, &subgroups, &vectors)?;
    LeanProject::discover().certify(&source, &names)
}

pub(crate) fn twist_table(g: &weyl_group::FinGroup, w: &weyl_topo::NCocycle) -> String {
    format!(
        "(⟨{}, #{:?}, {}, #{:?}⟩ : Twist)",
        g.order, g.mul, w.den, w.values
    )
}

pub fn cohomology<'a>(
    cocycles: impl Iterator<Item = &'a (weyl_group::FinGroup, weyl_topo::NCocycle)>,
    witnesses: &[weyl_topo::cohomology::CohomologyWitness],
) -> Result<(), String> {
    use weyl_topo::cohomology::CohomologyWitness;
    let mut tables = BTreeMap::new();
    let mut closed = BTreeSet::new();
    let mut claims = BTreeSet::new();
    // Intern the exact integer tables, including numerator representatives and
    // denominators. NCocycle equality itself identifies equivalent phase values.
    let mut table = |g: &weyl_group::FinGroup, w: &weyl_topo::NCocycle, cocycle: bool| {
        if g.order != w.order {
            return Err("cochain does not belong to the supplied group".to_string());
        }
        let next = tables.len();
        let id = *tables.entry(twist_table(g, w)).or_insert(next);
        if cocycle {
            closed.insert((id, w.degree));
        }
        Ok(format!("twistData{id}"))
    };
    for (g, w) in cocycles {
        table(g, w, true)?;
    }
    for witness in witnesses {
        match witness {
            CohomologyWitness::Equivalent(g, a, b, p) => {
                if a.degree != b.degree || a.degree.checked_sub(1) != Some(p.degree) {
                    return Err("inconsistent cochain degrees in equivalence witness".into());
                }
                let d = a.degree;
                let a = table(g, a, true)?;
                let b = table(g, b, true)?;
                let p = table(g, p, false)?;
                claims.insert(format!("Twist.equivalent {a} {b} {p} {d}"));
            }
            CohomologyWitness::Admissible(g, w, k, p) => {
                if w.degree != 3 || p.degree != 2 || p.order as usize != k.len() {
                    return Err("inconsistent subgroup trivialization".into());
                }
                let t = table(g, w, true)?;
                claims.insert(format!("{t}.trivializes #{k:?} {} #{:?}", p.den, p.values));
            }
        }
    }
    if tables.is_empty() {
        return Ok(());
    }
    let mut source = format!(
        "import Std\n{}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\nset_option Elab.async false\n",
        include_str!("../../../lean/TwistCheck.lean")
    );
    for (literal, id) in tables {
        writeln!(source, "def twistData{id} := {literal}").unwrap();
    }
    let mut names = Vec::new();
    let closure = closed
        .into_iter()
        .map(|(id, d)| format!("twistData{id}.closed {d}"));
    for (i, stmt) in closure.chain(claims).enumerate() {
        decide(&mut source, &mut names, format!("cochain{i}"), &stmt);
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
    let (mut source, mut names) = Table::modular_source(double.modular())?;
    provenance::group(
        double.n_anyons(),
        &characters::Characters::twisted(double, double.n)?.flat(&double.group),
        Some(twist_table(&double.group, &double.omega)),
        &mut source,
        &mut names,
    );
    for (i, (v, &(sub, psi))) in vectors.iter().zip(actions).enumerate() {
        if !psi.is_cochain_on(sub.len(), 2) {
            return Err("expected a 2-cochain on the specified subgroup".into());
        }
        let (den, values) = (psi.den, &psi.values);
        decide(
            &mut source,
            &mut names,
            format!("trivialization{i}"),
            &format!("twist.trivializes #{sub:?} {den} #{values:?}"),
        );
        decide(
            &mut source,
            &mut names,
            format!("modularBoundary{i}"),
            &format!("groupData.absorbs table #{sub:?} #{v:?} {den} #{values:?}"),
        );
    }
    LeanProject::discover().certify(&source, &names)
}

/// The normalized `S` and `T` of a modular category with its dimensions, as Lean reads them.
struct Table<'a> {
    n: u32,
    order: Cyclotomic,
    dims: Vec<Cyclotomic>,
    s: &'a [Vec<Cyclotomic>],
    t: &'a [Cyclotomic],
}

/// Shared witnesses for the numerical and the categorical checkers.
struct Witnesses {
    rows: Vec<ModularRow>,
    characters: Option<characters::Characters>,
    cyclic: Option<CyclicCoordinates>,
}

impl Witnesses {
    fn new(category: &ModularCategory, table: &Table<'_>) -> Result<Self, String> {
        let rows = table.rows()?;
        let characters = match &category.origin {
            weyl_topo::condensation::ModularOrigin::Double(d) => {
                Some(characters::Characters::new(d, table.n)?)
            }
            weyl_topo::condensation::ModularOrigin::Twisted(d) => {
                Some(characters::Characters::twisted(d, table.n)?)
            }
            _ => None,
        };
        let cyclic = category
            .cyclic_order()
            .map(|q| {
                CyclicCoordinates::from_spins(table.n, q, table.t)
                    .ok_or("invalid cyclic charge coordinates")
            })
            .transpose()?;
        Ok(Self {
            rows,
            characters,
            cyclic,
        })
    }

    fn double_characters(&self) -> Result<&characters::Characters, String> {
        self.characters
            .as_ref()
            .ok_or_else(|| "missing character table for D(G)".into())
    }
}

struct ModularRow {
    dual: usize,
    scaled: Vec<Cyclotomic>,
    products: Vec<Vec<(usize, u32)>>,
}

impl ModularRow {
    fn products_source(&self) -> String {
        array(self.products.iter().map(|ns| format!("{ns:?}")))
    }

    /// In a pointed category every product has exactly one simple summand.
    fn pointed_products(&self) -> Result<Vec<usize>, String> {
        self.products
            .iter()
            .map(|ns| match ns.as_slice() {
                &[(k, 1)] if k < self.products.len() => Ok(k),
                _ => Err("expected a single simple product with multiplicity one".into()),
            })
            .collect()
    }
}

impl<'a> Table<'a> {
    fn modular_source(data: ModularData<'a>) -> Result<(String, Vec<String>), String> {
        if data.n == 0 {
            return Err("invalid cyclotomic field order".into());
        }
        let integer = |d: u32| Cyclotomic::from_i64(data.n, d.into());
        let table = Self {
            n: data.n,
            order: integer(data.order),
            dims: data.anyons.iter().map(|a| integer(a.dim)).collect(),
            s: data.s,
            t: data.t,
        };
        table.source(&table.rows()?)
    }

    fn of_category(category: &'a ModularCategory) -> Self {
        Self {
            n: category.n,
            order: category.total_dim.clone(),
            dims: category.dims.clone(),
            s: &category.s,
            t: &category.t,
        }
    }

    fn rows(&self) -> Result<Vec<ModularRow>, String> {
        let m = self.dims.len();
        if self.n == 0
            || m == 0
            || self.s.len() != m
            || self.s.iter().any(|r| r.len() != m)
            || self.t.len() != m
        {
            return Err("invalid modular table dimensions".into());
        }
        if self.order.order() != self.n
            || self
                .s
                .iter()
                .flatten()
                .chain(&self.dims)
                .chain(self.t)
                .any(|v| v.order() != self.n)
        {
            return Err("modular matrix in a different cyclotomic field".into());
        }
        // The conjugate S row identifies the dual. Tensoring with an invertible
        // simple permutes the rows, so in that case we need just one row lookup
        // instead of m Verlinde sums. The kernel checks both witnesses in Data.row.
        let index: BTreeMap<_, _> = self.s.iter().enumerate().map(|(i, r)| (r, i)).collect();
        let inverses = self
            .dims
            .iter()
            .map(Cyclotomic::inv)
            .collect::<Option<Vec<_>>>()
            .ok_or("zero dimension")?;
        let conjugates: Vec<Vec<_>> = self
            .s
            .iter()
            .map(|r| r.iter().map(Cyclotomic::conj).collect())
            .collect();
        let mut rows: Vec<ModularRow> = Vec::with_capacity(m);
        for (i, row) in self.s.iter().enumerate() {
            let dual = *index
                .get(&conjugates[i])
                .ok_or("invalid charge conjugation")?;
            let scaled: Vec<_> = row.iter().map(|c| c * &self.order).collect();
            let ratios: Vec<_> = scaled.iter().zip(&inverses).map(|(s, d)| s * d).collect();
            // One spectrum for each unordered input pair. Lean checks
            // both orders even when they share the same candidate.
            let mut products: Vec<_> = rows.iter().map(|r| r.products[i].clone()).collect();
            for (j, other) in self.s.iter().enumerate().skip(i) {
                let product: Vec<_> = ratios.iter().zip(other).map(|(a, b)| a * b).collect();
                let mut ns = Vec::new();
                if self.dims[i].is_one() || self.dims[j].is_one() {
                    let k = *index.get(&product).ok_or("missing simple product")?;
                    ns.push((k, 1));
                } else {
                    for (k, dual) in conjugates.iter().enumerate() {
                        let c = verlinde_projection(&product, dual)
                            .ok_or("nonintegral fusion coefficient")?;
                        if c != 0 {
                            ns.push((k, c));
                        }
                    }
                }
                products.push(ns);
            }
            rows.push(ModularRow {
                dual,
                scaled,
                products,
            });
        }
        Ok(rows)
    }

    /// The checker, and `table` with its fusion rules.
    fn source(&self, witnesses: &[ModularRow]) -> Result<(String, Vec<String>), String> {
        let order = entry(self.n, &self.order)?;
        let dims = entries(self.n, &self.dims)?;
        let p = cyclotomic_polynomial(self.n);
        let mut source = include_str!("../../../lean/ModularCheck.lean").to_owned();
        source.push_str(
            "\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 16384\n",
        );
        let mut dual = Vec::new();
        let mut rows = Vec::new();
        let mut fusion = Vec::new();
        for row in witnesses {
            dual.push(row.dual);
            rows.push(entries(self.n, &row.scaled)?);
            fusion.push(row.products_source());
        }
        writeln!(
            source,
            "def table : Data := ⟨{:?}, {}, {}, {}, {}, {}, #{dual:?}, {}⟩",
            &p[..p.len() - 1],
            self.n,
            order,
            dims,
            array(rows),
            entries(self.n, self.t)?,
            array(fusion)
        )
        .unwrap();
        let mut names = Vec::new();
        decide(
            &mut source,
            &mut names,
            "modularShape".into(),
            "table.valid",
        );
        for i in 0..self.dims.len() {
            decide(
                &mut source,
                &mut names,
                format!("modularRow{i}"),
                &format!("table.row {i}"),
            );
        }
        Ok((source, names))
    }
}

fn entries<'a>(n: u32, items: impl IntoIterator<Item = &'a Cyclotomic>) -> Result<String, String> {
    let items: Result<Vec<_>, _> = items.into_iter().map(|c| entry(n, c)).collect();
    Ok(array(items?))
}

/// Each modular row contains rank² scalar products. For pairs of noninvertible
/// simples we also budget for a full Verlinde sum per output simple.
const DEFAULT_CATEGORY_WORK: usize = 500_000;

fn work_limit(value: Option<&str>) -> Result<usize, Failure> {
    match value {
        None => Ok(DEFAULT_CATEGORY_WORK),
        Some(text) => text.parse().map_err(|_| {
            Failure::NotRun("WEYL_LEAN_CATEGORY_WORK must be a nonnegative integer".into())
        }),
    }
}

/// Require complete proofs for all requested claims. Use [`check_claims`] to
/// inspect the finite checks and outstanding categorical obligations separately.
/// `WEYL_LEAN_CATEGORY_WORK` changes the work limit (default 500000).
pub fn check_category(category: &ModularCategory, claims: &[&ModularClaim]) -> Result<(), Failure> {
    let checks = check_claims(&LeanProject::discover(), category, claims)?;
    for (i, check) in checks.iter().enumerate() {
        if !check.is_complete() {
            return Err(Failure::NotRun(format!(
                "incomplete proof for claim {i}: {}",
                check.open.join("; ")
            )));
        }
    }
    Ok(())
}

/// Generate the standalone files for a bulk, starting with the modular identities.
/// A categorical witness may cover several claims, or just one construction.
/// Mark missing constructions in the export even when the finite table compiles.
pub fn certificates(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<Vec<Certificate>, Failure> {
    let (base, witnesses) = prepare(category, claims)?;
    let mut files = vec![base];
    let checks = process_constructions(
        category,
        claims,
        &witnesses,
        &mut Destination::Export(&mut files),
        0,
    )?;
    for (i, check) in checks.into_iter().enumerate() {
        for obligation in check.open {
            writeln!(files[0].source, "-- Open: claim {i} {obligation:?}").unwrap();
        }
    }
    Ok(files)
}

/// Each origin has a distinct construction. The categorical witnesses
/// and the finite relations refer to exactly the same fusion channels.
fn constructions(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
) -> Result<Vec<Certificate>, String> {
    use weyl_topo::condensation::ModularOrigin;
    for claim in claims {
        if let ModularClaim::Lagrangian(a) = claim {
            provenance::check_metadata(category, a)?;
        }
    }
    match &category.origin {
        ModularOrigin::Double(_) => match &witnesses.cyclic {
            Some(coords) => pointed::proofs(category, claims, coords, &witnesses.rows),
            None => double_trace::with_rows(category, claims, witnesses),
        },
        ModularOrigin::Twisted(_) => twisted_boundary::with_rows(category, claims, witnesses),
        ModularOrigin::Chiral(_) => chiral::proofs(category, claims),
    }
}

#[cfg(test)]
fn proofs(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<Vec<Certificate>, String> {
    constructions(
        category,
        claims,
        &Witnesses::new(category, &Table::of_category(category))?,
    )
}

/// With a family of simple objects `X : I → C`, the identity fixes every
/// boundary algebra, independently of the presentation of the bulk.
fn identities(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    source: &mut String,
    names: &mut Vec<String>,
    facts: &mut Vec<(usize, Fact)>,
) {
    let mut emitted = false;
    for (i, claim) in claims.iter().enumerate() {
        let ModularClaim::Symmetry(p) = claim else {
            continue;
        };
        if !p.iter().copied().eq(0..category.dims.len()) {
            continue;
        }
        if !emitted {
            source.insert_str(0, "import WeylLib.IdentityLift\n");
            writeln!(
                source,
                r#"def fixedImage (j : I) := (#{p:?} : Array I)[j.val]!
theorem fixedLift : WeylLib.Topo.IdentityLift X fixedImage :=
  WeylLib.Topo.identityLift X fixedImage (by decide +kernel)
#print axioms fixedLift"#
            )
            .unwrap();
            names.push("fixedLift".into());
            emitted = true;
        }
        facts.push((i, Fact::Lift));
        if !category.lagrangians.is_empty() {
            facts.push((i, Fact::Transport));
        }
    }
}

fn verify_file(project: &LeanProject, file: &Certificate) -> Result<(), Failure> {
    project
        .certify(&file.source, &file.names)
        .map_err(decision_failure)
}

fn decision_failure(error: String) -> Failure {
    if error.contains("Tactic `decide` proved that the proposition")
        && error.lines().any(|line| line.trim() == "is false")
    {
        Failure::Refuted(error)
    } else {
        Failure::NotRun(error)
    }
}

/// Record a categorical conclusion only after its own axiom audit. A valid
/// table without a lift, a module equivalence or a realization stays partial.
pub fn check_claims(
    project: &LeanProject,
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<Vec<weyl_core::LeanCheck>, Failure> {
    // Evaluate the submitted table first. In particular, failure to construct
    // witnesses for corrupted data must not hide a kernel refutation.
    let (base, witnesses) = prepare(category, claims)?;
    verify_file(project, &base)?;
    process_constructions(
        category,
        claims,
        &witnesses,
        &mut Destination::Kernel(project),
        0,
    )
}

enum Destination<'a> {
    Kernel(&'a LeanProject),
    Export(&'a mut Vec<Certificate>),
}

/// A failed construction cannot erase an independently checked table. Split
/// a batch only when Lean reached no verdict. A refutation is always final.
/// The export follows the same splits, reporting open claims in the original
/// numbering. Only the kernel path may return proved statements to callers.
fn process_constructions(
    category: &ModularCategory,
    claims: &[&ModularClaim],
    witnesses: &Witnesses,
    destination: &mut Destination<'_>,
    offset: usize,
) -> Result<Vec<weyl_core::LeanCheck>, Failure> {
    let mut facts = vec![BTreeSet::new(); claims.len()];
    let files = constructions(category, claims, witnesses).map_err(Failure::NotRun);
    let result = files.and_then(|files| {
        for mut file in files {
            if let Destination::Kernel(project) = destination {
                verify_file(project, &file)?;
            }
            file.record(&mut facts)?;
            if let Destination::Export(out) = destination {
                for (i, _) in &mut file.facts {
                    *i += offset;
                }
                out.push(file);
            }
        }
        Ok(())
    });
    match result {
        Err(Failure::NotRun(reason)) if claims.len() == 1 => {
            let mut partial = report::checked(category, claims[0], &facts[0]);
            partial
                .open
                .push(format!("categorical proof incomplete: {reason}"));
            return Ok(vec![partial]);
        }
        Err(Failure::NotRun(_)) if claims.len() > 1 => {
            let (left, right) = claims.split_at(claims.len() / 2);
            let mut checks = process_constructions(category, left, witnesses, destination, offset)?;
            checks.extend(process_constructions(
                category,
                right,
                witnesses,
                destination,
                offset + left.len(),
            )?);
            return Ok(checks);
        }
        _ => result?,
    }
    Ok(claims
        .iter()
        .zip(facts)
        .map(|(claim, verified)| report::checked(category, claim, &verified))
        .collect())
}

/// The finite data file. See [`certificates`] for the additional categorical witnesses.
pub fn category_source(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<(String, Vec<String>), Failure> {
    let (file, _) = prepare(category, claims)?;
    Ok((file.source, file.names))
}

fn prepare(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<(Certificate, Witnesses), Failure> {
    let rank = category.dims.len();
    if category.n == 0 {
        return Err(Failure::NotRun("invalid cyclotomic order".into()));
    }
    let noninvertible = category.dims.iter().filter(|d| !d.is_one()).count();
    let work = rank
        .saturating_pow(3)
        .saturating_add(rank.saturating_mul(noninvertible).saturating_pow(2))
        .saturating_mul(weyl_num::totient(category.n));
    let limit = work_limit(std::env::var("WEYL_LEAN_CATEGORY_WORK").ok().as_deref())?;
    if work > limit {
        return Err(Failure::NotRun(format!(
            "rank {rank} over ℚ(ζ_{}) exceeds the kernel budget ({work} > {limit}, set WEYL_LEAN_CATEGORY_WORK to raise it)",
            category.n
        )));
    }
    let table = Table::of_category(category);
    let witnesses = Witnesses::new(category, &table).map_err(Failure::NotRun)?;
    let (mut source, mut names) = table.source(&witnesses.rows).map_err(Failure::NotRun)?;
    provenance::append(category, &witnesses, &mut source, &mut names).map_err(Failure::NotRun)?;
    if claims.iter().any(|c| matches!(c, ModularClaim::NoExchange)) {
        source.push_str(
            include_str!("../../../lean/WeylLib/ExchangeSearch.lean")
                .trim_start_matches("import Std"),
        );
        source.push_str(include_str!("../../../lean/ExchangeCheck.lean"));
        let vectors = restriction::listed(category);
        writeln!(source, "def listed : List (Array Nat) := [{vectors}]").unwrap();
        decide(
            &mut source,
            &mut names,
            "listedValid".into(),
            "listed.all table.boundary",
        );
        decide(
            &mut source,
            &mut names,
            "noExchange".into(),
            "table.noExchange listed",
        );
        writeln!(source, "theorem fixedBoundaries : table.Fixed listed := Data.fixed_of_noExchange noExchange\n#print axioms fixedBoundaries").unwrap();
        names.push("fixedBoundaries".into());
    }
    let mut branching_checks = false;
    for (i, claim) in claims.iter().enumerate() {
        let mut goals = Vec::new();
        match claim {
            ModularClaim::Lagrangian(algebra) => {
                let v = &algebra.multiplicities;
                goals.extend(
                    provenance::boundary_goals(category, algebra).map_err(Failure::NotRun)?,
                );
                let b = &algebra.boundary;
                if b.branching_complete {
                    let tables = |t: &[Vec<Vec<u32>>]| {
                        array(t.iter().map(|m| array(m.iter().map(|r| format!("#{r:?}")))))
                    };
                    writeln!(
                        source,
                        "def boundary{i} : Boundary := ⟨{}, {}, {}⟩",
                        entries(category.n, &b.simple_dims).map_err(Failure::NotRun)?,
                        tables(&b.fusion_rules),
                        array(b.branching.iter().map(|r| format!("#{r:?}")))
                    )
                    .unwrap();
                    goals.push(format!("boundary{i}.ring table"));
                    goals.push(format!("boundary{i}.branches table #{v:?}"));
                    let additional = provenance::branching_goals(category, algebra, i);
                    if !additional.is_empty() && !branching_checks {
                        source.push_str(include_str!("../../../lean/BranchingCheck.lean"));
                        branching_checks = true;
                    }
                    goals.extend(additional);
                    if matches!(
                        category.origin,
                        weyl_topo::condensation::ModularOrigin::Chiral(_)
                    ) {
                        goals.push(format!("chiral.diagonal boundary{i} #{v:?}"));
                    }
                    goals.extend(
                        (0..b.simple_dims.len()).map(|x| format!("boundary{i}.associative {x}")),
                    );
                    goals
                        .extend((0..rank).map(|a| format!("boundary{i}.multiplicative table {a}")));
                }
            }
            ModularClaim::NotLagrangian(v) => goals.extend([
                format!("table.candidate #{v:?}"),
                format!("(!table.boundary #{v:?})"),
            ]),
            ModularClaim::Symmetry(perm) => goals.push(format!("table.symmetry #{perm:?}")),
            ModularClaim::NotSymmetry(perm) => goals.extend([
                format!("table.selfMap #{perm:?}"),
                format!("(!table.symmetry #{perm:?})"),
            ]),
            ModularClaim::NoExchange => {} // all such claims concern the same list
        }
        for (k, goal) in goals.iter().enumerate() {
            decide(&mut source, &mut names, format!("claim{i}_{k}"), goal);
        }
    }
    pointed::append(
        &mut source,
        &mut names,
        category,
        claims,
        witnesses.cyclic.as_ref(),
    );
    Ok((
        Certificate {
            source,
            names,
            facts: Vec::new(),
        },
        witnesses,
    ))
}

/// Why a certificate was not accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The kernel evaluated a claim to be false.
    Refuted(String),
    /// Lean reached no verdict.
    NotRun(String),
}

pub(crate) fn double_source(
    double: &weyl_topo::QuantumDouble,
    subgroups: &[Vec<u32>],
    vectors: &[Vec<u32>],
) -> Result<(String, Vec<String>), String> {
    if vectors.len() != subgroups.len() {
        return Err("each subgroup requires one boundary vector".into());
    }
    let (mut source, mut names) = Table::modular_source(double.modular())?;
    let chars = characters::Characters::new(double, double.n)?;
    provenance::group(
        double.n_anyons(),
        &chars.flat(&double.group),
        None,
        &mut source,
        &mut names,
    );
    for (i, (k, v)) in subgroups.iter().zip(vectors).enumerate() {
        decide(
            &mut source,
            &mut names,
            format!("modularBoundary{i}"),
            &format!("groupData.absorbs table #{k:?} #{v:?} 1 #[]"),
        );
    }
    Ok((source, names))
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
    metric_group_status(theory, subgroup).map_err(|failure| match failure {
        Failure::Refuted(error) | Failure::NotRun(error) => error,
    })
}

pub fn lagrangian_status(
    theory: &weyl_group::AbelianDouble,
    subgroup: &weyl_group::AnyonSubgroup,
) -> Result<(), Failure> {
    metric_group_status(theory, Some(subgroup))
}

pub fn metric_group_status(
    theory: &impl weyl_group::AnyonTheory,
    subgroup: Option<&weyl_group::AnyonSubgroup>,
) -> Result<(), Failure> {
    let project = LeanProject::discover();
    if let Some(reason) = project.unavailable() {
        return Err(Failure::NotRun(reason));
    }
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
def op (a b : Nat) := (product[a]!)[b]!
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
    project.certify(&source, &names).map_err(decision_failure)
}

#[cfg(test)]
mod tests {
    use super::{Failure, ModularCategory, Table, work_limit};
    use weyl_group::FinGroup;
    use weyl_topo::{FusionData, modular};

    #[test]
    fn sparse_channels_match_individual_verlinde_coefficients() {
        for category in [
            ModularCategory::from_quantum_double(FinGroup::symmetric(3)).unwrap(),
            ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap(),
            ModularCategory::from_chiral_double("Fibonacci", FusionData::fibonacci()).unwrap(),
            ModularCategory::from_chiral_double("Ising", FusionData::ising()).unwrap(),
        ] {
            let table = Table::of_category(&category);
            let rows = table.rows().unwrap();
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(
                    Some(row.dual),
                    modular::conjugate(category.n, &category.s, i)
                );
                for (j, product) in row.products.iter().enumerate() {
                    let expected: Vec<_> = (0..rows.len())
                        .filter_map(|k| {
                            let n = modular::verlinde(category.n, &category.s, i, j, k).unwrap();
                            (n > 0).then_some((k, n))
                        })
                        .collect();
                    assert_eq!(product, &expected, "{}: {i} ⊗ {j}", category.name);
                }
            }
        }
    }

    #[test]
    fn malformed_modular_rows_cannot_supply_witnesses() {
        let mut category = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
        category.s[1].pop();
        let n = category.n;
        assert!(Table::of_category(&category).rows().is_err());
        assert_eq!(modular::conjugate(n, &category.s, 0), None);
        assert_eq!(modular::verlinde(n, &category.s, 1, 0, 2), None);
        category.s[1].push(weyl_num::Cyclotomic::zero(n + 1));
        assert!(Table::of_category(&category).rows().is_err());
        assert_eq!(modular::conjugate(n, &category.s, 1), None);
        assert_eq!(modular::verlinde(n, &category.s, 1, 0, 2), None);
    }

    #[test]
    fn category_budget_has_a_finite_default_and_allows_explicit_limits() {
        assert_eq!(work_limit(None), Ok(500_000));
        assert_eq!(work_limit(Some("2000000")), Ok(2_000_000));
        assert_eq!(work_limit(Some("0")), Ok(0));
        assert!(matches!(work_limit(Some("-1")), Err(Failure::NotRun(_))));
    }
}
