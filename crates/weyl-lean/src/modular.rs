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
mod restriction;
mod twisted_boundary;

use crate::lean::{LeanProject, decide};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use weyl_num::{Cyclotomic, Rational, cyclotomic_polynomial};
use weyl_topo::condensation::{CyclicCoordinates, ModularCategory, ModularClaim};
use weyl_topo::lift::{Search, SkipReason};
use weyl_topo::modular::{ModularData, verlinde_projection};

/// Extra conclusions established by a categorical construction. Base modular
/// identities alone do not supply any of these witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fact {
    /// Simple objects, dimensions, twists and links without a channel witness.
    Spectrum,
    /// Full categorical realization, including fusion.
    Traces,
    Algebra,
    Modules,
    Branching,
    Lift,
    Transport,
    Obstruction,
    Restriction,
}

/// A claim can require several audited declarations (for example, one
/// transport per listed boundary). Each declaration has its own obligation.
#[derive(Debug)]
struct Obligation {
    claim: (usize, Fact),
    theorem: String,
}

#[derive(Debug, Default)]
pub struct Obligations {
    declarations: Vec<Obligation>,
    skipped: Vec<(usize, SkipReason)>,
}

/// The presentation and indices determine the expected type independently of
/// the declaration being audited. No emitter supplies a proposition string.
#[derive(Clone, Copy)]
enum Context {
    Twisted(twisted_boundary::RealizationForm),
    Electric,
    Subgroup,
    Identity,
    Double,
    Induced(usize),
    DoubleModules(usize, weyl_topo::condensation::GroupBoundaryKind),
    Braiding(Action),
    OnSimples(Action),
    Boundary(Action, usize, usize),
    Orbit(usize),
    Stabilizer,
    Fixed(bool),
    Excluded(bool),
    CyclicTrace,
    CyclicFusion,
    CyclicDimension,
    Support(usize),
    Cyclic,
    CyclicTransport(usize, usize),
    Chiral,
    ChiralAction { factor: bool },
    ChiralExclusion(usize),
}
#[derive(Clone, Copy)]
enum Action {
    Word,
    Abelian,
    Pointed,
    Gauge,
    Duality,
}
impl Action {
    fn scope(self, i: usize) -> String {
        if matches!(self, Self::Duality) {
            format!("Duality{i}")
        } else {
            format!("Exchange{i}")
        }
    }
    fn functor(self, i: usize) -> String {
        let f = match self {
            Self::Word => "step.functor",
            Self::Abelian | Self::Duality => "lift.functor",
            Self::Gauge => "auto.centerFunctor",
            Self::Pointed => "lift.central",
        };
        format!("{}.{f}", self.scope(i))
    }
}

fn required_proposition(fact: Fact, context: Context, i: usize) -> String {
    use Context::*;
    use Fact::*;
    use twisted_boundary::RealizationForm;
    use weyl_topo::condensation::GroupBoundaryKind;
    match (fact, context) {
        (Spectrum, Twisted(RealizationForm::MatrixSpectrum)) => "data.Spectrum z X".into(),
        (Traces, Twisted(RealizationForm::FullFusion)) => "data.Realization z X fusion".into(),
        (Traces, Twisted(RealizationForm::Pointed)) => "data.Realization z X".into(),
        (Traces, Twisted(RealizationForm::MonomialIntrinsic(n))) => {
            format!("data.Realization z X (fun i j k => data.rank {n} i j k)")
        }
        (Algebra, Electric) => format!("∀ j, Module.finrank ℂ (X j ⟶ (Electric.algebra w).X) = mult{i} j"),
        (Modules | Branching, Electric) => format!("Electric.Concrete X branch{i} fusion{i}"),
        (Algebra, Subgroup) => format!("∀ j, Module.finrank ℂ (X j ⟶ Subgroup{i}.algebra.X) = Subgroup{i}.mult j"),
        (Modules | Branching, Subgroup) => format!("PointedData.SubgroupData.Boundary Subgroup{i}.algebra.toCondensableAlgebra X Subgroup{i}.rep Subgroup{i}.branch Subgroup{i}.rules"),
        (Lift | Transport, Identity) => "WeylLib.Topo.IdentityLift X fixedImage".into(),
        (Traces, Double) => "Nonempty traceTable.Realization".into(),
        (Algebra, Induced(k)) => format!("∃ R : traceTable.Realization, ∀ j, Induced{k}.data.A.multiplicity (R.labels j) = Induced{k}.v j"),
        (Branching, Induced(k)) => format!("∃ R : traceTable.Realization, (∀ j, Induced{k}.data.A.multiplicity (R.labels j) = Induced{k}.v j) ∧ Nonempty (Induced{k}.data.Branching R Induced{k}.branch)"),
        (Modules, DoubleModules(k, kind)) => {
            let target = match kind {
                GroupBoundaryKind::Electric => "VecG Label".into(),
                GroupBoundaryKind::Magnetic => "RepG Label".into(),
                GroupBoundaryKind::Hecke => format!("Hecke Induced{k}.data"),
            };
            format!("Nonempty (MonoidalEquivalence Induced{k}.data ({target}))")
        }
        (Lift, Braiding(a)) => {
            let f = a.functor(i);
            if matches!(a, Action::Word) { format!("{f}.IsEquivalence ∧ Nonempty {f}.Braided") } else { format!("Nonempty {f}.Braided ∧ {f}.IsEquivalence ∧ {f}.Linear ℂ") }
        }
        (Lift, OnSimples(a)) => {
            let f = a.functor(i);
            let scope = a.scope(i);
            match a {
                Action::Word | Action::Abelian => format!("∀ (R : traceTable.Realization) (j : I), Nonempty ({f}.obj (TraceTable.simpleObject (R.labels j)) ≅ TraceTable.simpleObject (R.labels ({scope}.image j)))"),
                _ => format!("∀ j : I, Nonempty ({f}.obj (X j) ≅ X ({scope}.image j))"),
            }
        }
        (Transport, Boundary(a, x, y)) => {
            let f = a.functor(i);
            match a {
                Action::Word => format!("Nonempty (Mon.mk Induced{y}.data.A.X ≅ {f}.mapMon.obj (Mon.mk Induced{x}.data.A.X))"),
                Action::Abelian => format!("{f}.mapMon.obj (Mon.mk Induced{x}.data.A.X) ≅ Mon.mk Induced{y}.data.A.X"),
                Action::Pointed => format!("letI := Exchange{i}.lift.centralBraided; Nonempty ({f}.mapMon.obj presented{x} ≅ presented{y})"),
                Action::Gauge => format!("Nonempty ({f}.mapMon.obj (Mon.mk (Electric.algebra w).X) ≅ Mon.mk (Electric.algebra w).X)"),
                Action::Duality => unreachable!("duality uses the entire orbit"),
            }
        }
        (Transport, Orbit(count)) => format!("∃ A : Fin {count} → WeylLib.Topo.LagrangianAlgebra (TwistedDouble w), (∀ b j, Module.finrank ℂ (X j ⟶ (A b).X) = Duality{i}.boundaryMult b j) ∧ ∀ b, Nonempty (Duality{i}.lift.functor.mapMon.obj (Mon.mk (A b).X) ≅ Mon.mk (A (Duality{i}.target b)).X)"),
        (Restriction, Stabilizer) => format!("∀ (F : TwistedDouble w ⥤ TwistedDouble w) [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F], ¬ WeylLib.Topo.Symmetry.Acts X F Refused{i}.image"),
        (Restriction, Fixed(double) | Excluded(double)) => {
            let model = if double { "∀ R : traceTable.Realization, (labelModel R)" } else { "labelModel" };
            if matches!(context, Fixed(_)) { format!("{model}.Fixed boundaryVectors") } else { format!("{model}.Excluded proposed{i}") }
        }
        (Obstruction, Double) => format!("∀ R : traceTable.Realization, ¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs (fun j => TraceTable.simpleObject (R.labels j)) candidate{i} A"),
        (Obstruction, Cyclic | Electric) => {
            let family = if matches!(context, Cyclic) { "P" } else { "X" };
            format!("¬ ∃ A, WeylLib.Topo.BoundaryObstruction.Occurs {family} candidate{i} A")
        }
        (Traces, CyclicTrace) => "(∀ i j, WeylLib.Cohomology.TwistedDouble.trace ((charge (chart.c i)).obj ⊗ (charge (chart.c j)).obj) ((β_ (charge (chart.c j)).obj (charge (chart.c i)).obj).inv ≫ (β_ (charge (chart.c i)).obj (charge (chart.c j)).obj).inv) = Scalar.eval (zeta q) (links i j)) ∧ (∀ i, WeylLib.Cohomology.TwistedDouble.rotation (charge (chart.c i)).obj = Scalar.eval (zeta q) (spins i) • 𝟙 _) ∧ (∀ X : Z q, Simple X → ∃ i, Nonempty (X ≅ (charge (chart.c i)).obj)) ∧ (∀ i j, ((charge (chart.c i)).obj ≅ (charge (chart.c j)).obj) → i = j)".into(),
        (Traces, CyclicFusion) => "(letI := (double q).braided; Nonempty (Realize.functor q).Braided) ∧ (Realize.functor q).IsEquivalence ∧ (Realize.functor q).Linear ℂ ∧ ∀ i j, Nonempty ((charge (chart.c i)).obj ⊗ (charge (chart.c j)).obj ≅ (charge (chart.c (chart.product i j))).obj)".into(),
        (Traces, CyclicDimension) => "(∀ i, WeylLib.Cohomology.TwistedDouble.trace (charge (chart.c i)).obj (𝟙 _) = Scalar.eval (zeta q) (dims i)) ∧ (∀ i, WeylLib.Topo.FusionCategory.fpdim (charge (chart.c i)).obj = 1) ∧ Scalar.eval (zeta q) total = q ∧ (∑ i, WeylLib.Topo.FusionCategory.fpdim (C := Z q) (WeylLib.Topo.FusionCategory.representative i) ^ 2) = (q : ℝ) ^ 2".into(),
        (Algebra, Support(h)) => format!("∀ j, Module.finrank ℂ ((charge (chart.c j)).obj ⟶ support{h}.algebra.X) = mult{h} j"),
        (Modules, Support(h)) => format!("let D := support{h}.orbit; let X := fun x => D.free (chart.c (section{i}.rep x)); D.H = support{h}.subgroup ∧ Nonempty (D.RightModule ≌ Action D.H) ∧ D.TensorModel ∧ Nonempty D.equivalence.functor.Monoidal ∧ (∀ M N P : D.RightModule, Nonempty ((M ⊗ N ⟶ P) ≃ D.Balanced M N P)) ∧ (∀ x y z a b, D.phase a y * D.phase (D.carry x y * a * b) z * D.twist.phase x y z = D.phase b z * D.phase a (y * z)) ∧ (∀ x, Simple (X x)) ∧ (∀ M : D.RightModule, Simple M → ∃ x, Nonempty (M ≅ X x)) ∧ (∀ x y, Nonempty (X x ≅ X y) ↔ x = y) ∧ (∀ a x, branches{i} a x ≤ 1 ∧ (branches{i} a x = 1 ↔ Nonempty (D.free (chart.c a) ≅ X x))) ∧ (∀ x y z, fusion{i} x y z ≤ 1 ∧ (fusion{i} x y z = 1 ↔ Nonempty (X x ⊗ X y ≅ X z)))"),
        (Branching, Support(h)) => format!("let X := fun x => support{h}.free (chart.c (section{i}.rep x)); let Y := fun x => WeylLib.Cohomology.TwistedDouble.line support{h}.orbit.twist (section{i}.labels x); (∀ x, Simple (X x)) ∧ (∀ M : support{h}.algebra.Modules, Simple M → ∃ x, Nonempty (M ≅ X x)) ∧ (∀ x y, Nonempty (X x ≅ X y) ↔ x = y) ∧ (∀ a x, Module.finrank ℂ (support{h}.free (chart.c a) ⟶ X x) = branches{i} a x) ∧ (∀ x y z, Module.finrank ℂ (Y x ⊗ Y y ⟶ Y z) = fusion{i} x y z)"),
        (Lift, Cyclic) => format!("Nonempty sym{i}.central.Braided ∧ sym{i}.central.IsEquivalence ∧ sym{i}.central.Linear ℂ ∧ ∀ j, Nonempty (sym{i}.central.obj (charge (chart.c j)).obj ≅ (charge (chart.c (perm{i} j))).obj)"),
        (Transport, CyclicTransport(a, b)) => format!("letI := sym{i}.centralBraided; Nonempty (sym{i}.central.mapMon.obj support{a}.algebra.toMon ≅ support{b}.algebra.toMon)"),
        (Traces, Chiral) => "raw.Realizes W z".into(),
        (Algebra | Branching | Modules, Chiral) => format!("Symbols.Diag.Verified coherence over pairedBraid positive bimodule (Input.multiplicity K{i}) (Input.coefficient B{i}) (Input.coefficient M{i})"),
        (Lift, ChiralAction { factor }) => {
            let coherence = if factor { format!("assocLeft{i} assocRight{i}") } else { format!("paths{i}") };
            let args = format!("raw W root primitive pairedBraid liftCheck{i} {coherence}");
            let image = if factor { format!("image{i}") } else { format!("chart{i}.image") };
            format!("let T := chart{i}.lift {args}; letI := ((raw.symbols z).paired (fun a b c => Entry.eval z (Input.rev W a b c))).monoidal pairedBraid.toFusion; letI := pairedBraid.braided; T.functor.IsEquivalence ∧ T.functor.Additive ∧ T.functor.Linear ℂ ∧ Nonempty T.functor.Braided ∧ ∀ j, Nonempty (T.functor.obj (Symbols.point (Input.pairIndex j)) ≅ Symbols.point (Input.pairIndex ({image} j)))")
        }
        (Transport, ChiralAction { factor }) => {
            let coherence = if factor { format!("assocLeft{i} assocRight{i}") } else { format!("paths{i}") };
            let args = format!("raw W root primitive pairedBraid liftCheck{i} {coherence}");
            format!("let T := chart{i}.lift {args}; letI := Symbols.fusion (coherence.pairedDuality pairedBraid) (positive.paired (fun a b c => Entry.eval z (Input.rev W a b c))); letI := pairedBraid.braided; letI := T.braided pairedBraid; let A := Symbols.Diag.lagrangian coherence over pairedBraid positive bimodule; T.functor.mapMon.obj (Mon.mk A.X) ≅ Mon.mk A.X")
        }
        (Obstruction, ChiralExclusion(r)) => format!("letI := Symbols.fusion ((Symbols.Realization.coherence traces).pairedDuality pairedBraid) (positive.paired (fun a b c => Entry.eval z (Input.rev W a b c))); letI := pairedBraid.braided; ¬ ∃ A : WeylLib.Topo.LagrangianAlgebra (Symbols.Family (Fin {r} × Fin {r})), ∀ a, Module.finrank ℂ (Symbols.point a ⟶ A.X) = Input.multiplicity K{i} a"),
        _ => panic!("unsupported context for {fact:?}"),
    }
}

impl Obligations {
    fn witness_from_search<T>(&mut self, claim: usize, search: Search<T>) -> Option<T> {
        match search {
            Search::Found(witness) => Some(witness),
            Search::Exhausted => None,
            Search::Skipped(reason) => {
                self.skipped.push((claim, reason));
                None
            }
        }
    }

    fn certify(
        &mut self,
        source: &mut String,
        i: usize,
        fact: Fact,
        theorem: impl AsRef<str>,
        context: Context,
    ) {
        self.certify_many(source, [i], fact, theorem, context)
    }
    fn certify_many(
        &mut self,
        source: &mut String,
        indices: impl IntoIterator<Item = usize>,
        fact: Fact,
        theorem: impl AsRef<str>,
        context: Context,
    ) {
        let theorem = theorem.as_ref();
        let mut seen = BTreeSet::new();
        for i in indices {
            let expected = required_proposition(fact, context, i);
            if seen.insert(expected.clone()) {
                let scope = match (fact, context) {
                    (_, Context::DoubleModules(..)) => {
                        "open CategoryTheory WeylLib.Topo.DoubleRep.BoundaryData in\n"
                    }
                    (_, Context::Braiding(_) | Context::OnSimples(_) | Context::Boundary(..)) => {
                        "open CategoryTheory in\n"
                    }
                    (Fact::Modules | Fact::Branching, Context::Support(_)) => {
                        "open scoped Classical in\n"
                    }
                    (_, Context::ChiralAction { .. } | Context::ChiralExclusion(_)) => {
                        "open CategoryTheory MonoidalCategory Symbols in\n"
                    }
                    _ => "",
                };
                writeln!(source, "{scope}example : {expected} := {theorem}").unwrap();
            }
            self.declarations.push(Obligation {
                claim: (i, fact),
                theorem: theorem.to_owned(),
            });
        }
    }
    fn lift(&mut self, source: &mut String, i: usize, a: Action) {
        let scope = a.scope(i);
        self.certify(
            source,
            i,
            Fact::Lift,
            format!("{scope}.braidedLift"),
            Context::Braiding(a),
        );
        self.certify(
            source,
            i,
            Fact::Lift,
            format!("{scope}.onSimples"),
            Context::OnSimples(a),
        );
    }
    fn exchange(
        &mut self,
        source: &mut String,
        i: usize,
        a: Action,
        targets: impl Iterator<Item = (usize, usize)>,
    ) {
        for (j, (x, y)) in targets.enumerate() {
            self.certify(
                source,
                i,
                Fact::Transport,
                format!("Exchange{i}.Transport{j}.transport"),
                Context::Boundary(a, x, y),
            );
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = &(usize, Fact)> {
        self.declarations.iter().map(|o| &o.claim)
    }

    pub fn contains(&self, claim: &(usize, Fact)) -> bool {
        self.iter().any(|c| c == claim)
    }

    pub fn is_empty(&self) -> bool {
        self.declarations.is_empty()
    }
}

/// The audit also includes auxiliary declarations without a reportable fact.
pub struct Certificate {
    pub source: String,
    pub names: Vec<String>,
    pub facts: Obligations,
}

impl Certificate {
    fn witness(source: String, names: Vec<String>, facts: Obligations) -> Result<Self, String> {
        for obligation in &facts.declarations {
            if !names.contains(&obligation.theorem) {
                return Err(format!(
                    "unaudited theorem {} for {:?}",
                    obligation.theorem, obligation.claim
                ));
            }
        }
        Ok(Self {
            source,
            names,
            facts,
        })
    }

    fn record(&self, facts: &mut [BTreeSet<Fact>]) -> Result<(), Failure> {
        for &(index, fact) in self.facts.iter() {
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
    let project = LeanProject::discover();
    let table = Table::of_data(data)?;
    let pos = table.positivity_certificate()?;
    let (mut source, checks) = table.source(&table.rows()?)?;
    let mut names = Vec::new();
    checks.emit(&mut source, &mut names);
    for (i, v) in vectors.iter().enumerate() {
        decide(
            &mut source,
            &mut names,
            format!("modularBoundary{i}"),
            &format!("table.boundary #{v:?}"),
        );
    }
    project.certify(&source, &names)?;
    project.certify(&pos.source, &pos.names)
}

/// Also require the character presentation of this specific group double.
pub fn check_double(double: &weyl_topo::QuantumDouble) -> Result<(), String> {
    let project = LeanProject::discover();
    let pos = Table::of_data(double.modular())?.positivity_certificate()?;
    let (source, names) = double_source(double, &[], &[])?;
    project.certify(&source, &names)?;
    project.certify(&pos.source, &pos.names)
}

pub fn check_subgroups(
    double: &weyl_topo::QuantumDouble,
    multiplicities: impl Fn(&[u32]) -> Result<Vec<u32>, String>,
) -> Result<(), String> {
    let project = LeanProject::discover();
    let pos = Table::of_data(double.modular())?.positivity_certificate()?;
    let subgroups = double.group.subgroups();
    let vectors = subgroups
        .iter()
        .map(|k| multiplicities(k))
        .collect::<Result<Vec<_>, _>>()?;
    let (source, names) = double_source(double, &subgroups, &vectors)?;
    project.certify(&source, &names)?;
    project.certify(&pos.source, &pos.names)
}

pub(crate) fn twist_table(g: &weyl_group::FinGroup, w: &weyl_topo::NCocycle) -> String {
    format!(
        "(⟨{}, #{:?}, {}, #{:?}⟩ : Twist)",
        g.order, g.mul, w.den, w.values
    )
}

fn cohomology_source<'a>(
    cocycles: impl Iterator<Item = &'a (weyl_group::FinGroup, weyl_topo::NCocycle)>,
    witnesses: &[weyl_topo::cohomology::CohomologyWitness],
) -> Result<Option<(String, Vec<String>)>, String> {
    use weyl_topo::cohomology::CohomologyWitness;
    let mut group_ids = BTreeMap::new();
    let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut cochain_ids = BTreeMap::new();
    let mut cochains: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut closed = BTreeSet::new();
    let mut equiv_witnesses = BTreeSet::new();
    let mut triv_witnesses = BTreeSet::new();
    // Intern groups and exact integer cochain tables (including numerator
    // representatives and denominators). NCocycle equality itself identifies
    // equivalent phase values.
    let mut table = |g: &weyl_group::FinGroup, w: &weyl_topo::NCocycle, cocycle: bool| {
        if g.order != w.order {
            return Err("cochain does not belong to the supplied group".to_string());
        }
        let gkey = (g.order, g.mul.clone());
        let gid = *group_ids.entry(gkey.clone()).or_insert_with(|| {
            let id = groups.len();
            groups.push(gkey);
            id
        });
        let ckey = (gid, w.den, w.values.clone());
        let cid = *cochain_ids.entry(ckey).or_insert_with(|| {
            let id = cochains.len();
            cochains.push((w.den, w.values.clone()));
            id
        });
        if cocycle {
            closed.insert((gid, cid, w.degree));
        }
        Ok((gid, cid))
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
                let (gid, a_cid) = table(g, a, true)?;
                let (_, b_cid) = table(g, b, true)?;
                let (_, p_cid) = table(g, p, false)?;
                equiv_witnesses.insert((gid, a_cid, b_cid, p_cid, d));
            }
            CohomologyWitness::Admissible(g, w, k, p) => {
                if w.degree != 3 || p.degree != 2 || p.order as usize != k.len() {
                    return Err("inconsistent subgroup trivialization".into());
                }
                let (gid, w_cid) = table(g, w, true)?;
                triv_witnesses.insert((gid, w_cid, k.clone(), p.den, p.values.clone()));
            }
        }
    }
    if cochains.is_empty() {
        return Ok(None);
    }
    let mut source = String::from(
        "import WeylLib.AnomalyBridge\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\nset_option Elab.async false\n",
    );
    let mut names = Vec::new();
    for (gid, (order, mul)) in groups.iter().enumerate() {
        writeln!(source, "def groupN{gid} : ℕ := {order}").unwrap();
        writeln!(source, "def groupProd{gid} : Array ℕ := #{mul:?}").unwrap();
        decide(
            &mut source,
            &mut names,
            format!("groupValid{gid}"),
            &format!("WeylLib.AnomalyBridge.groupCheck groupN{gid} groupProd{gid}"),
        );
    }
    for (cid, (den, values)) in cochains.iter().enumerate() {
        writeln!(source, "def cochainDen{cid} : ℕ := {den}").unwrap();
        writeln!(source, "def cochainVal{cid} : Array ℕ := #{values:?}").unwrap();
    }
    for (i, &(gid, cid, d)) in closed.iter().enumerate() {
        let check_name = format!("cochainClosed{i}");
        let bridge_name = format!("cochainClosedBridge{i}");
        decide(
            &mut source,
            &mut names,
            check_name.clone(),
            &format!(
                "WeylLib.AnomalyBridge.closedCheck groupN{gid} groupProd{gid} cochainDen{cid} cochainVal{cid} {d}"
            ),
        );
        writeln!(
            source,
            "theorem {bridge_name} :\n  let ω := WeylLib.AnomalyBridge.ofIntTable cochainDen{cid}\n    (fun w : Fin {d} → (WeylLib.AnomalyBridge.groupTable_of_bool groupN{gid} groupProd{gid} groupValid{gid}).Carrier =>\n      ((cochainVal{cid}[WeylLib.AnomalyBridge.wordIdx groupN{gid} w]! : ℕ) : ℤ))\n  WeylLib.AnomalyBridge.Normalized ω ∧ WeylLib.AnomalyBridge.IsCocycle ω :=\n  WeylLib.AnomalyBridge.closed_implies_normalized_cocycle groupValid{gid} {check_name}\n#print axioms {bridge_name}"
        )
        .unwrap();
        names.push(bridge_name);
    }
    for (i, &(gid, a_cid, b_cid, p_cid, d)) in equiv_witnesses.iter().enumerate() {
        let k = d - 1;
        let check_name = format!("cochainEquiv{i}");
        let bridge_name = format!("cochainEquivBridge{i}");
        decide(
            &mut source,
            &mut names,
            check_name.clone(),
            &format!(
                "WeylLib.AnomalyBridge.equivCheck groupN{gid} groupProd{gid} cochainDen{a_cid} cochainVal{a_cid} cochainDen{b_cid} cochainVal{b_cid} cochainDen{p_cid} cochainVal{p_cid} {d}"
            ),
        );
        writeln!(
            source,
            "theorem {bridge_name} :\n  WeylLib.AnomalyBridge.Cohomologous\n    (G := (WeylLib.AnomalyBridge.groupTable_of_bool groupN{gid} groupProd{gid} groupValid{gid}).Carrier)\n    (WeylLib.AnomalyBridge.ofIntTable cochainDen{a_cid}\n      (fun w : Fin ({k} + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool groupN{gid} groupProd{gid} groupValid{gid}).Carrier =>\n        ((cochainVal{a_cid}[WeylLib.AnomalyBridge.wordIdx groupN{gid} w]! : ℕ) : ℤ)))\n    (WeylLib.AnomalyBridge.ofIntTable cochainDen{b_cid}\n      (fun w : Fin ({k} + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool groupN{gid} groupProd{gid} groupValid{gid}).Carrier =>\n        ((cochainVal{b_cid}[WeylLib.AnomalyBridge.wordIdx groupN{gid} w]! : ℕ) : ℤ))) :=\n  WeylLib.AnomalyBridge.equiv_implies_cohomologous groupValid{gid} {check_name}\n#print axioms {bridge_name}"
        )
        .unwrap();
        names.push(bridge_name);
    }
    for (i, (gid, w_cid, sub, p_den, p_values)) in triv_witnesses.iter().enumerate() {
        writeln!(source, "def trivSub{i} : Array ℕ := #{sub:?}").unwrap();
        writeln!(source, "def trivDen{i} : ℕ := {p_den}").unwrap();
        writeln!(source, "def trivVal{i} : Array ℕ := #{p_values:?}").unwrap();
        let check_name = format!("cochainTriv{i}");
        let bridge_name = format!("cochainTrivBridge{i}");
        decide(
            &mut source,
            &mut names,
            check_name.clone(),
            &format!(
                "WeylLib.AnomalyBridge.trivializesCheck groupN{gid} groupProd{gid} cochainDen{w_cid} cochainVal{w_cid} trivSub{i} trivDen{i} trivVal{i}"
            ),
        );
        writeln!(
            source,
            "theorem {bridge_name} :\n  Function.Injective\n    (WeylLib.AnomalyBridge.homOfBool\n      (WeylLib.AnomalyBridge.trivializesCheck_subGroup {check_name})\n      groupValid{gid}\n      (WeylLib.AnomalyBridge.trivializesCheck_hom {check_name})) ∧\n  WeylLib.AnomalyBridge.IsNormalizedCoboundary\n    (G := (WeylLib.AnomalyBridge.groupTable_of_bool trivSub{i}.size\n      (WeylLib.AnomalyBridge.subProd groupN{gid} groupProd{gid} trivSub{i})\n      (WeylLib.AnomalyBridge.trivializesCheck_subGroup {check_name})).Carrier)\n    (WeylLib.AnomalyBridge.pullback\n      (WeylLib.AnomalyBridge.homOfBool\n        (WeylLib.AnomalyBridge.trivializesCheck_subGroup {check_name})\n        groupValid{gid}\n        (WeylLib.AnomalyBridge.trivializesCheck_hom {check_name}))\n      (WeylLib.AnomalyBridge.ofIntTable cochainDen{w_cid}\n        (fun w : Fin (2 + 1) → (WeylLib.AnomalyBridge.groupTable_of_bool groupN{gid} groupProd{gid} groupValid{gid}).Carrier =>\n          ((cochainVal{w_cid}[WeylLib.AnomalyBridge.wordIdx groupN{gid} w]! : ℕ) : ℤ)))) :=\n  WeylLib.AnomalyBridge.trivializes_implies_pullback_coboundary groupValid{gid} {check_name}\n#print axioms {bridge_name}"
        )
        .unwrap();
        names.push(bridge_name);
    }
    Ok(Some((source, names)))
}

pub fn cohomology<'a>(
    cocycles: impl Iterator<Item = &'a (weyl_group::FinGroup, weyl_topo::NCocycle)>,
    witnesses: &[weyl_topo::cohomology::CohomologyWitness],
) -> Result<(), String> {
    let Some((source, names)) = cohomology_source(cocycles, witnesses)? else {
        return Ok(());
    };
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
    let mut checks = Checks::default();
    provenance::group(
        double.n_anyons(),
        &characters::Characters::twisted(double, double.n)?.flat(&double.group),
        Some(twist_table(&double.group, &double.omega)),
        &mut source,
        &mut checks,
    );
    checks.emit(&mut source, &mut names);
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
    let project = LeanProject::discover();
    let pos = Table::of_data(double.modular())?.positivity_certificate()?;
    project.certify(&source, &names)?;
    project.certify(&pos.source, &pos.names)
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
    fn of_data(data: ModularData<'a>) -> Result<Self, String> {
        if data.n == 0 {
            return Err("invalid cyclotomic field order".into());
        }
        let integer = |d: u32| Cyclotomic::from_i64(data.n, d.into());
        Ok(Self {
            n: data.n,
            order: integer(data.order),
            dims: data.anyons.iter().map(|a| integer(a.dim)).collect(),
            s: data.s,
            t: data.t,
        })
    }

    fn modular_source(data: ModularData<'a>) -> Result<(String, Vec<String>), String> {
        let table = Self::of_data(data)?;
        let (mut source, checks) = table.source(&table.rows()?)?;
        let mut names = Vec::new();
        checks.emit(&mut source, &mut names);
        Ok((source, names))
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
    fn source(&self, witnesses: &[ModularRow]) -> Result<(String, Checks), String> {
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
        let mut checks = Checks::default();
        checks.witness("modularShape".into(), "table.valid");
        for i in 0..self.dims.len() {
            checks.witness(format!("modularRow{i}"), &format!("table.row {i}"));
        }
        Ok((source, checks))
    }

    /// Standalone semantic positivity certificate instantiating
    /// `WeylLib.ModularPositivityBridge.positive_sound` on `table.order` and every `table.d[i]`
    /// at the primitive root `exp(2πi / n) : ℂ`.
    fn positivity_certificate(&self) -> Result<Certificate, String> {
        if self.n == 0 {
            return Err("invalid cyclotomic field order".into());
        }
        let order = entry(self.n, &self.order)?;
        let dims = entries(self.n, &self.dims)?;
        let p = cyclotomic_polynomial(self.n);
        let n = self.n;
        let mut source = String::from(
            "import WeylLib.ModularPositivityBridge\n\
             open WeylLib.ModularPositivityBridge\n\
             set_option maxHeartbeats 8000000\n\
             set_option maxRecDepth 16384\n\n",
        );
        writeln!(source, "def posP : Val := {:?}", &p[..p.len() - 1]).unwrap();
        writeln!(source, "abbrev posN : ℕ := {n}").unwrap();
        writeln!(source, "def posOrder : Val := {order}").unwrap();
        writeln!(source, "def posDims : Array Val := {dims}\n").unwrap();
        writeln!(
            source,
            "theorem modularCyclotomicRoot :\n  evalVal (Complex.exp (2 * Real.pi * Complex.I / posN)) posP =\n    -(Complex.exp (2 * Real.pi * Complex.I / posN)) ^ posP.length := by\n  set z : ℂ := Complex.exp (2 * Real.pi * Complex.I / posN)\n  have h : IsPrimitiveRoot z {n} := Complex.isPrimitiveRoot_exp {n} (by decide)"
        )
        .unwrap();
        let mut nonzero = "(one_ne_zero : (1 : ℂ) ≠ 0)".to_string();
        let mut product = "(1 : ℂ)".to_string();
        let polynomial = |d: u32| {
            cyclotomic_polynomial(d)
                .iter()
                .rev()
                .fold("0".to_owned(), |s, c| format!("({c} + z * {s})"))
        };
        for d in (1..n).filter(|d| n.is_multiple_of(*d)) {
            let poly = polynomial(d);
            let factor = (1..d)
                .filter(|e| d.is_multiple_of(*e))
                .map(polynomial)
                .fold("1".to_string(), |x, y| format!("{x} * {y}"));
            writeln!(
                source,
                "  have nz{d} : ({poly} : ℂ) ≠ 0 := by\n    intro bad\n    apply (show ¬ {n} ∣ {d} by decide)\n    rw [← h.pow_eq_one_iff_dvd]\n    linear_combination ({factor} : ℂ) * bad"
            )
            .unwrap();
            nonzero = format!("(mul_ne_zero {nonzero} nz{d})");
            product = format!("({product} * {poly})");
        }
        writeln!(
            source,
            "  have hzero : evalVal z posP + z ^ posP.length = 0 := by\n    apply (mul_eq_zero.mp (show (evalVal z posP + z ^ posP.length) * {product} = 0 from ?_)).resolve_right {nonzero}\n    simp only [posP, evalVal_cons, evalVal_nil, List.length_cons, List.length_nil, Int.cast_zero, Int.cast_one, Int.cast_neg, Int.cast_ofNat]\n    linear_combination h.pow_eq_one\n  exact eq_neg_of_add_eq_zero_left hzero\n#print axioms modularCyclotomicRoot\n"
        )
        .unwrap();
        writeln!(
            source,
            "theorem modularOrderPositive :\n  0 < (evalVal (Complex.exp (2 * Real.pi * Complex.I / posN)) posOrder).re ∧\n  (evalVal (Complex.exp (2 * Real.pi * Complex.I / posN)) posOrder).im = 0 :=\n  positive_sound (by decide) (by decide) modularCyclotomicRoot (by decide +kernel)\n#print axioms modularOrderPositive\n"
        )
        .unwrap();
        writeln!(
            source,
            "theorem modularDimsPositive :\n  ∀ i : Fin posDims.size,\n    0 < (evalVal (Complex.exp (2 * Real.pi * Complex.I / posN)) posDims[i.val]!).re ∧\n    (evalVal (Complex.exp (2 * Real.pi * Complex.I / posN)) posDims[i.val]!).im = 0 := by\n  intro i\n  refine positive_sound (by decide) (by decide) modularCyclotomicRoot ?_\n  exact List.all_eq_true.mp\n    (by decide +kernel : (List.range posDims.size).all\n      (fun j => positive posP posN posDims[j]!) = true)\n    i.val (List.mem_range.mpr i.isLt)\n#print axioms modularDimsPositive"
        )
        .unwrap();
        Ok(Certificate {
            source,
            names: vec![
                "modularCyclotomicRoot".into(),
                "modularOrderPositive".into(),
                "modularDimsPositive".into(),
            ],
            facts: Default::default(),
        })
    }
}

/// Semantic cyclotomic positivity certificate for a [`ModularCategory`], certifying
/// via `WeylLib.ModularPositivityBridge.positive_sound` that `total_dim` and every
/// quantum dimension `dims[i]` evaluate to strictly positive reals at `exp(2πi / n)`.
pub fn positivity_certificate(category: &ModularCategory) -> Result<Certificate, String> {
    Table::of_category(category).positivity_certificate()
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
    let (base, witnesses, _) = prepare(category, claims)?;
    let pos = positivity_certificate(category).map_err(Failure::NotRun)?;
    let mut files = vec![base, pos];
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
    facts: &mut Obligations,
    theorem: &str,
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
            names.push(theorem.into());
            emitted = true;
        }
        facts.certify(source, i, Fact::Lift, theorem, Context::Identity);
        if !category.lagrangians.is_empty() {
            facts.certify(source, i, Fact::Transport, theorem, Context::Identity);
        }
    }
}

fn verify_file(project: &LeanProject, file: &Certificate) -> Result<(), Failure> {
    project
        .certify(&file.source, &file.names)
        .map_err(Failure::NotRun)
}

/// Derived dual and fusion tables must pass the checker in *both* files.
/// In particular a bad product cannot make a boundary check refutable.
/// Construction certificates never enter either list.
#[derive(Default)]
struct Checks {
    consequences: Vec<(String, String)>,
    witnesses: Vec<(String, String)>,
    submitted: Vec<(String, String)>,
}
impl Checks {
    fn witness(&mut self, name: String, goal: &str) {
        self.witnesses.push((name, goal.into()));
    }
    fn submitted(&mut self, name: String, goal: &str) {
        self.submitted.push((name, goal.into()));
    }

    fn emit_witnesses(&self, source: &mut String, names: &mut Vec<String>) {
        for (name, goal) in &self.witnesses {
            decide(source, names, name.clone(), goal);
        }
        for (name, proof) in &self.consequences {
            writeln!(source, "def {name} := {proof}\n#print axioms {name}").unwrap();
            names.push(name.clone());
        }
    }
    fn emit(&self, source: &mut String, names: &mut Vec<String>) {
        self.emit_witnesses(source, names);
        for (name, goal) in &self.submitted {
            decide(source, names, name.clone(), goal);
        }
    }

    fn refutation(&self, mut data: String) -> Certificate {
        let mut names = Vec::new();
        self.emit_witnesses(&mut data, &mut names);
        let goals = self
            .submitted
            .iter()
            .map(|(_, goal)| format!("({goal})"))
            .collect::<Vec<_>>();
        let conjunction = if goals.is_empty() {
            "true".to_owned()
        } else {
            goals.join(" && ")
        };
        writeln!(data,"theorem submittedDataRefuted : ({conjunction}) = false := by decide +kernel\n#print axioms submittedDataRefuted").unwrap();
        names.push("submittedDataRefuted".into());
        Certificate {
            source: data,
            names,
            facts: Default::default(),
        }
    }
}

fn verify_data(
    project: &LeanProject,
    positive: &Certificate,
    negative: &Certificate,
) -> Result<(), Failure> {
    verify_file(project, positive).map_err(|error| {
        if verify_file(project, negative).is_ok() {
            Failure::Refuted("Lean certified that the submitted checks do not all hold".into())
        } else {
            error
        }
    })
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
    let (base, witnesses, negative) = prepare(category, claims)?;
    verify_data(project, &base, &negative)?;
    let pos = positivity_certificate(category).map_err(Failure::NotRun)?;
    verify_file(project, &pos)?;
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
/// an unsuccessful batch to preserve independently certifiable witnesses.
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
    let mut skipped = Vec::new();
    let files = constructions(category, claims, witnesses).map_err(Failure::NotRun);
    let result = files.and_then(|files| {
        for mut file in files {
            skipped.append(&mut file.facts.skipped);
            if let Destination::Kernel(project) = destination {
                verify_file(project, &file)?;
            }
            file.record(&mut facts)?;
            if let Destination::Export(out) = destination {
                for obligation in &mut file.facts.declarations {
                    obligation.claim.0 += offset;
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
            report_skips(std::slice::from_mut(&mut partial), skipped);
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
    let mut checks: Vec<_> = claims
        .iter()
        .zip(facts)
        .map(|(claim, verified)| report::checked(category, claim, &verified))
        .collect();
    report_skips(&mut checks, skipped);
    Ok(checks)
}

fn report_skips(checks: &mut [weyl_core::LeanCheck], skipped: Vec<(usize, SkipReason)>) {
    for (i, reason) in skipped {
        if !checks[i].open.is_empty() {
            checks[i].open.push(match reason {
                SkipReason::Other(message) => message,
                _ => format!("symmetry search skipped: {reason}"),
            });
        }
    }
}

/// The finite data file. See [`certificates`] for the additional categorical witnesses.
pub fn category_source(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<(String, Vec<String>), Failure> {
    let (file, _, _) = prepare(category, claims)?;
    Ok((file.source, file.names))
}

fn prepare(
    category: &ModularCategory,
    claims: &[&ModularClaim],
) -> Result<(Certificate, Witnesses, Certificate), Failure> {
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
    let (mut source, mut checks) = table.source(&witnesses.rows).map_err(Failure::NotRun)?;
    provenance::append(category, &witnesses, &mut source, &mut checks).map_err(Failure::NotRun)?;
    if claims.iter().any(|c| matches!(c, ModularClaim::NoExchange)) {
        source.push_str(
            include_str!("../../../lean/WeylLib/ExchangeSearch.lean")
                .trim_start_matches("import Std"),
        );
        source.push_str(include_str!("../../../lean/ExchangeCheck.lean"));
        let vectors = restriction::listed(category);
        writeln!(source, "def listed : List (Array Nat) := [{vectors}]").unwrap();
        checks.witness("listedValid".into(), "listed.all table.boundary");
        checks.submitted("noExchange".into(), "table.noExchange listed");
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
            checks.submitted(format!("claim{i}_{k}"), goal);
        }
    }
    let negative = checks.refutation(source.clone());
    let mut names = Vec::new();
    checks.emit(&mut source, &mut names);
    if claims.iter().any(|c| matches!(c, ModularClaim::NoExchange)) {
        writeln!(source, "theorem fixedBoundaries : table.Fixed listed := Data.fixed_of_noExchange noExchange\n#print axioms fixedBoundaries").unwrap();
        names.push("fixedBoundaries".into());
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
            facts: Default::default(),
        },
        witnesses,
        negative,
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
    let mut checks = Checks::default();
    provenance::group(
        double.n_anyons(),
        &chars.flat(&double.group),
        None,
        &mut source,
        &mut checks,
    );
    checks.emit(&mut source, &mut names);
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
    certify_metric(&LeanProject::discover(), theory, subgroup)
}

fn metric_group_certificates(
    theory: &impl weyl_group::AnyonTheory,
    subgroup: Option<&weyl_group::AnyonSubgroup>,
) -> (Certificate, Certificate) {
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
    let mut base = format!(
        "import WeylLib.MetricGroup\nset_option maxHeartbeats 8000000\ndef phases : Array (Nat × Nat) := {phases}\ndef product : Array (Array Nat) := {product}\n"
    );
    let mut checks = Checks::default();
    checks.witness(
        "metricGroup".into(),
        "WeylLib.MetricGroup.metric phases product",
    );
    if let Some(group) = subgroup {
        let labels = group.elements.iter().map(|a| a.0).collect::<Vec<_>>();
        writeln!(base, "def labels : List Nat := {labels:?}").unwrap();
        checks.submitted(
            "condensed".into(),
            "WeylLib.MetricGroup.lagrangian phases product labels",
        );
    }
    let negative = checks.refutation(base.clone());
    let mut source = format!("import WeylLib.MetricGroupBridge\n{base}");
    let mut names = Vec::new();
    checks.emit(&mut source, &mut names);
    writeln!(
        source,
        "theorem metric_nondegenerate :\n  \
             ∀ x : WeylLib.MetricGroupBridge.MetricCarrier phases product metricGroup,\n    \
               x ≠ 1 → ∃ y, WeylLib.MetricGroupBridge.braidForm x y ≠ 0 :=\n  \
           fun x hx => WeylLib.MetricGroupBridge.braid_nondegenerate x hx\n\
         #print axioms metric_nondegenerate"
    )
    .unwrap();
    names.push("metric_nondegenerate".into());
    if subgroup.is_some() {
        writeln!(
            source,
            "theorem lagrangian_bosonic_sound :\n  \
                 ∀ x ∈ WeylLib.MetricGroupBridge.lagrangianSubgroup metricGroup condensed,\n    \
                   WeylLib.MetricGroupBridge.theta x = 0 :=\n  \
               fun _ hx => WeylLib.MetricGroupBridge.lagrangian_bosonic hx\n\
             #print axioms lagrangian_bosonic_sound\n\
             theorem lagrangian_self_orthogonal_sound :\n  \
                 ∀ x : WeylLib.MetricGroupBridge.MetricCarrier phases product metricGroup,\n    \
                   x ∈ WeylLib.MetricGroupBridge.lagrangianSubgroup metricGroup condensed ↔\n      \
                     ∀ a ∈ WeylLib.MetricGroupBridge.lagrangianSubgroup metricGroup condensed,\n        \
                       WeylLib.MetricGroupBridge.braidForm a x = 0 :=\n  \
               WeylLib.MetricGroupBridge.lagrangian_self_orthogonal (h := metricGroup) (hl := condensed)\n\
             #print axioms lagrangian_self_orthogonal_sound\n\
             theorem lagrangian_card_sq_sound :\n  \
                 Fintype.card (WeylLib.MetricGroupBridge.lagrangianSubgroup metricGroup condensed) ^ 2 =\n    \
                   Fintype.card (WeylLib.MetricGroupBridge.MetricCarrier phases product metricGroup) :=\n  \
               WeylLib.MetricGroupBridge.lagrangian_card_sq (h := metricGroup) (hl := condensed)\n\
             #print axioms lagrangian_card_sq_sound"
        )
        .unwrap();
        names.push("lagrangian_bosonic_sound".into());
        names.push("lagrangian_self_orthogonal_sound".into());
        names.push("lagrangian_card_sq_sound".into());
    }
    (
        Certificate {
            source,
            names,
            facts: Default::default(),
        },
        negative,
    )
}

fn certify_metric(
    project: &LeanProject,
    theory: &impl weyl_group::AnyonTheory,
    subgroup: Option<&weyl_group::AnyonSubgroup>,
) -> Result<(), Failure> {
    if let Some(reason) = project.unavailable() {
        return Err(Failure::NotRun(reason));
    }
    let (positive, negative) = metric_group_certificates(theory, subgroup);
    verify_data(project, &positive, &negative)
}

#[cfg(test)]
mod tests {
    use super::{Failure, ModularCategory, Table, work_limit};
    use weyl_group::FinGroup;
    use weyl_topo::{FusionData, modular};

    #[test]
    fn skipped_search_only_explains_open_claims() {
        use super::{Fact, ModularClaim, Obligations, Search, SkipReason, report, report_skips};
        let category = ModularCategory::from_twisted_double(FinGroup::cyclic(2), &[1]).unwrap();
        let claim = ModularClaim::Symmetry(vec![0, 1, 2, 3]);
        let mut facts = Obligations::default();
        for i in 0..2 {
            facts.witness_from_search::<()>(
                i,
                Search::Skipped(SkipReason::AutomorphismLimit(10 + i)),
            );
        }
        let mut checks = [
            report::checked(&category, &claim, &[Fact::Traces].into()),
            report::checked(
                &category,
                &claim,
                &[Fact::Traces, Fact::Lift, Fact::Transport].into(),
            ),
        ];
        report_skips(&mut checks, facts.skipped);
        assert!(
            checks[0]
                .open
                .iter()
                .any(|s| s.contains("automorphism limit of 10"))
        );
        assert!(!checks[0].open.iter().any(|s| s.contains("11")));
        assert!(checks[1].is_complete());
    }

    #[test]
    fn modular_emitters_only_register_typed_obligations() {
        fn check(path: &std::path::Path) {
            if path.is_dir() {
                for entry in std::fs::read_dir(path).unwrap() {
                    check(&entry.unwrap().path());
                }
            } else if path.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(path).unwrap();
                for pattern in [
                    concat!("use_", "matrix"),
                    concat!(".bi", "nd("),
                    concat!("facts.", "0"),
                ] {
                    assert!(
                        !text.contains(pattern),
                        "{} contains {pattern}",
                        path.display()
                    );
                }
            }
        }
        check(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/modular"));
    }

    #[test]
    fn unavailable_metric_verifier_is_not_a_refutation() {
        let project = super::LeanProject::at("/missing/weyl/lean");
        let theory = weyl_group::AbelianDouble::from_group(FinGroup::cyclic(2));
        assert!(matches!(
            super::certify_metric(&project, &theory, None),
            Err(Failure::NotRun(_))
        ));
    }

    #[test]
    fn metric_group_certificate_instantiates_semantic_bridge_theorems() {
        use weyl_group::AnyonTheory;
        let theory = weyl_group::AbelianDouble::from_group(FinGroup::cyclic(2));
        let subgroup = theory.lagrangians().into_iter().next().unwrap();
        let (cert, _) = super::metric_group_certificates(&theory, Some(&subgroup));
        assert!(cert.source.contains("import WeylLib.MetricGroupBridge"));
        assert_eq!(crate::lean::forbidden_word(&cert.source), None);
        for expected in [
            "metricGroup",
            "condensed",
            "metric_nondegenerate",
            "lagrangian_bosonic_sound",
            "lagrangian_self_orthogonal_sound",
            "lagrangian_card_sq_sound",
        ] {
            assert!(
                cert.names.iter().any(|n| n == expected),
                "missing audited theorem {expected}"
            );
            assert!(
                cert.source.contains(&format!("#print axioms {expected}")),
                "missing axiom audit for {expected}"
            );
        }
    }

    #[test]
    fn obligations_require_audited_names_and_witness_failure_stays_open() {
        use super::{Certificate, Fact, LeanProject, Obligations, verify_file};
        let mut source = String::from(
            "import Std\nnamespace traceTable\ndef Realization := Nat\nend traceTable\ntheorem broken : True := by trivial\n#print axioms broken\n",
        );
        let mut facts = Obligations::default();
        facts.certify(
            &mut source,
            0,
            Fact::Traces,
            "broken",
            super::Context::Double,
        );
        assert!(source.contains("example : Nonempty traceTable.Realization := broken"));
        assert!(Certificate::witness(source.clone(), vec!["other".into()], facts).is_err());
        let project = LeanProject::discover();
        if project.unavailable().is_some() {
            return;
        }
        let mut facts = Obligations::default();
        let mut text = source.split("example :").next().unwrap().to_owned();
        project.certify(&text, &["broken".into()]).unwrap();
        facts.certify(&mut text, 0, Fact::Traces, "broken", super::Context::Double);
        let file = Certificate::witness(text, vec!["broken".into()], facts).unwrap();
        assert!(matches!(
            verify_file(&project, &file),
            Err(Failure::NotRun(_))
        ));
    }

    #[test]
    fn bad_fusion_witness_cannot_refute_a_submitted_claim() {
        let cat = ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap();
        let table = Table::of_category(&cat);
        let mut rows = table.rows().unwrap();
        rows[0].products[0].clear();
        let (mut source, mut checks) = table.source(&rows).unwrap();
        // A product-dependent goal also fails for this corrupted row.
        checks.submitted("support".into(), "table.supportsProducts #[1,0,0,0]");
        let negative = checks.refutation(source.clone());
        let goal = negative
            .source
            .split_once("theorem submittedDataRefuted :")
            .unwrap()
            .1;
        assert!(!goal.contains("table.row") && !goal.contains("table.valid"));
        let mut names = vec![];
        checks.emit(&mut source, &mut names);
        let positive = super::Certificate {
            source,
            names,
            facts: Default::default(),
        };
        let project = super::LeanProject::discover();
        if project.unavailable().is_none() {
            assert!(matches!(
                super::verify_data(&project, &positive, &negative),
                Err(Failure::NotRun(_))
            ));
        }
    }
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
    fn positivity_certificate_instantiates_positive_sound_for_integer_and_irrational_dims() {
        for category in [
            ModularCategory::from_quantum_double(FinGroup::cyclic(2)).unwrap(),
            ModularCategory::from_chiral_double("Fibonacci", FusionData::fibonacci()).unwrap(),
            ModularCategory::from_chiral_double("Ising", FusionData::ising()).unwrap(),
        ] {
            let cert = super::positivity_certificate(&category).unwrap();
            assert!(cert.source.contains("import WeylLib.ModularPositivityBridge"));
            assert!(cert.source.contains("positive_sound"));
            assert_eq!(crate::lean::forbidden_word(&cert.source), None);
            for expected in [
                "modularCyclotomicRoot",
                "modularOrderPositive",
                "modularDimsPositive",
            ] {
                assert!(
                    cert.names.iter().any(|n| n == expected),
                    "{}: missing audited theorem {expected}",
                    category.name
                );
                assert!(
                    cert.source.contains(&format!("#print axioms {expected}")),
                    "{}: missing axiom audit for {expected}",
                    category.name
                );
            }
        }
    }

    #[test]
    fn cohomology_certificate_emits_mathlib_semantic_bridge_theorems() {
        use weyl_topo::{
            GroupCohomology, NCocycle, cohomology::CohomologyWitness, trivializes_on_subgroup,
        };
        let z2 = FinGroup::cyclic(2);
        let h3 = GroupCohomology::compute(&z2, 3).unwrap();
        let w = h3.generator(0).unwrap();
        let zero = NCocycle::trivial(2, 3);
        let p_eq = h3.equivalence_witness(&w, &w).unwrap().unwrap();
        let p_triv = trivializes_on_subgroup(&w, &z2, &[0]).unwrap().unwrap();
        let witnesses = [
            CohomologyWitness::Equivalent(z2.clone(), w.clone(), w.clone(), p_eq),
            CohomologyWitness::Admissible(z2.clone(), w.clone(), vec![0], p_triv),
        ];
        let (source, names) = super::cohomology_source([&(z2.clone(), zero)].into_iter(), &witnesses)
            .unwrap()
            .unwrap();
        assert!(source.contains("import WeylLib.AnomalyBridge"));
        assert!(source.contains("WeylLib.AnomalyBridge.closed_implies_normalized_cocycle"));
        assert!(source.contains("WeylLib.AnomalyBridge.equiv_implies_cohomologous"));
        assert!(source.contains("WeylLib.AnomalyBridge.trivializes_implies_pullback_coboundary"));
        assert_eq!(crate::lean::forbidden_word(&source), None);
        for expected in [
            "groupValid0",
            "cochainClosed0",
            "cochainClosedBridge0",
            "cochainClosed1",
            "cochainClosedBridge1",
            "cochainEquiv0",
            "cochainEquivBridge0",
            "cochainTriv0",
            "cochainTrivBridge0",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "missing audited theorem {expected}"
            );
            assert!(
                source.contains(&format!("#print axioms {expected}")),
                "missing axiom audit for {expected}"
            );
        }
    }

    #[test]
    fn category_budget_has_a_finite_default_and_allows_explicit_limits() {
        assert_eq!(work_limit(None), Ok(500_000));
        assert_eq!(work_limit(Some("2000000")), Ok(2_000_000));
        assert_eq!(work_limit(Some("0")), Ok(0));
        assert!(matches!(work_limit(Some("-1")), Err(Failure::NotRun(_))));
    }
}
