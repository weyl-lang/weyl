//! Boundary condensation (`T-Bdy` stabilizer centralizer quotient), local symplectic
//! syndrome synthesis, conserved stabilizer sets `Cons(H)` (`E0320`), `T-Braid` (`E0340`),
//! and `T-Ham` boundary net-charge absorption (`E0311`, `E0360`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_canonical::{PauliAxis, Phase};
use weyl_group::{AnyonId, AnyonSubgroup, AnyonTheory};
use weyl_syntax::{ClaimCause, ClaimDecision, ClaimFailure, DiagCode, Diagnostic, Span};

use crate::traits::{ChargeTheory, GradingGroup, PauliGrading, SiteRef, TopoTheory};
use crate::ty::{
    AnyonCharge, ChargeSet, GradeSet, NonUniqueFusion, OpTy, PauliGrade, RegionClassId,
    SyndromeError,
};

/// Vertical layer domain of a stabilizer family on a 2D cylinder / strip.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum YDomain {
    /// Active on every integer vertex row `0..=W`.
    VertexRows,
    /// Active on every plaquette row `0..W`.
    PlaquetteRows,
    /// Active only on a single boundary row (`y = 0` or `y = W`).
    SingleRow { at_top: bool },
    /// Active only on an explicit constant row `y`.
    ExplicitY(i32),
}

impl YDomain {
    pub fn y_rows(self, height_w: i32) -> Vec<i32> {
        match self {
            Self::VertexRows => (0..=height_w).collect(),
            Self::PlaquetteRows => (0..height_w).collect(),
            Self::SingleRow { at_top: false } => vec![0],
            Self::SingleRow { at_top: true } => vec![height_w],
            Self::ExplicitY(y) => vec![y],
        }
    }
}

/// Specification of one stabilizer family (e.g., `A_v`, `B_p`, `P_i`) on a lattice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StabilizerFamilySpec {
    pub family: SmolStr,
    pub templates_by_region: BTreeMap<RegionClassId, PauliGrade>,
    pub y_domain: YDomain,
    /// Anyon excitation emitted when $\omega(\text{op}, S) = 1$.
    pub excitation: AnyonId,
    /// Dual loop anyon probed by this stabilizer (used for automatic `T-Braid` cross-checks).
    pub dual_probe: Option<AnyonId>,
}

/// Registered lattice stabilizer catalog for size-independent `syndrome`, `Cons(H)`,
/// and boundary absorption checks.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StabilizerCatalog {
    pub families: Vec<StabilizerFamilySpec>,
    pub region_rep_y: BTreeMap<RegionClassId, i32>,
    pub ref_height_w: i32,
    pub bottom_region: Option<RegionClassId>,
    pub top_region: Option<RegionClassId>,
    pub condensed_boundaries: BTreeMap<RegionClassId, AnyonSubgroup>,
}

impl StabilizerCatalog {
    pub fn new(ref_height_w: i32) -> Self {
        Self {
            families: Vec::new(),
            region_rep_y: BTreeMap::new(),
            ref_height_w: ref_height_w.max(3),
            bottom_region: None,
            top_region: None,
            condensed_boundaries: BTreeMap::new(),
        }
    }

    pub fn region_for_y(&self, y: i32) -> RegionClassId {
        if y == 0
            && let Some(r) = self.bottom_region
        {
            return r;
        }
        if y == self.ref_height_w
            && let Some(r) = self.top_region
        {
            return r;
        }
        for (&reg, &rep) in &self.region_rep_y {
            if rep == y {
                return reg;
            }
        }
        RegionClassId(0)
    }

    /// Every row of the reference strip that belongs to region class `region`.
    ///
    /// A region class is a set of translation-equivalent rows, not a single row: results
    /// computed for one member must be transported to all of them.
    pub fn rows_of_region(&self, region: RegionClassId) -> Vec<i32> {
        (0..=self.ref_height_w)
            .filter(|&y| self.region_for_y(y) == region)
            .collect()
    }

    pub fn template_for_y<'a>(
        &'a self,
        fam: &'a StabilizerFamilySpec,
        y: i32,
    ) -> Option<&'a PauliGrade> {
        let reg = self.region_for_y(y);
        if let Some(t) = fam.templates_by_region.get(&reg) {
            return Some(t);
        }
        match fam.y_domain {
            YDomain::VertexRows | YDomain::PlaquetteRows => {
                fam.templates_by_region.get(&RegionClassId(0))
            }
            YDomain::SingleRow { .. } | YDomain::ExplicitY(_) => {
                if fam.templates_by_region.len() == 1 {
                    fam.templates_by_region.values().next()
                } else {
                    None
                }
            }
        }
    }
}

/// Synthesize the `ChargeSet` (local symplectic syndrome) of `grade` placed at the
/// representative cell `(0, y_rep)` of `region` against all stabilizers in `catalog`.
///
/// Fails with [`SyndromeError::NonUniqueFusion`] when two excitations at one stabilizer
/// have no unique fusion channel (only possible for a non-abelian `theory`), and with
/// [`SyndromeError::UnknownGrade`] when `grade` is unknown.
pub fn synth_syndrome<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    grade: &GradeSet,
    region: RegionClassId,
) -> Result<ChargeSet, SyndromeError> {
    let y_rep = catalog.region_rep_y.get(&region).copied().unwrap_or(1);
    synth_syndrome_at_row(catalog, theory, grade, y_rep)
}

/// The anyon charges of a stabilizer model: a generator's charge is its syndrome against
/// the stabilizers of `catalog`, and charges fuse in `theory`.
#[derive(Debug, Copy, Clone)]
pub struct SyndromeCharges<'a, T> {
    pub catalog: &'a StabilizerCatalog,
    pub theory: &'a T,
}

impl<T: AnyonTheory> ChargeTheory for SyndromeCharges<'_, T> {
    type Elem = AnyonCharge;
    type Error = SyndromeError;
    type Generator = PauliAxis;
    fn dual(&self, a: &AnyonCharge) -> AnyonCharge {
        a.dual_in(self.theory)
    }

    fn of_generator(&self, axis: PauliAxis, site: &SiteRef) -> Result<AnyonCharge, SyndromeError> {
        if self.catalog.families.is_empty() {
            return Ok(AnyonCharge::trivial());
        }
        let grade = GradeSet::Single(PauliGrade::single(site.offset, site.label.clone(), axis));
        Ok(
            match synth_syndrome(self.catalog, self.theory, &grade, site.region)? {
                ChargeSet::Single(charge) => charge,
                ChargeSet::Mixed(_) => AnyonCharge::trivial(),
            },
        )
    }

    fn fuse(&self, a: &AnyonCharge, b: &AnyonCharge) -> smallvec::SmallVec<[AnyonCharge; 2]> {
        a.fuse_channels(self.theory, b)
    }

    fn is_trivial(&self, a: &AnyonCharge) -> bool {
        a.is_trivial()
    }
}

/// Like [`synth_syndrome`], but with `grade` placed at an explicit row `y` of the
/// reference strip instead of the representative row of a region class.
pub fn synth_syndrome_at_row<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    grade: &GradeSet,
    y_rep: i32,
) -> Result<ChargeSet, SyndromeError> {
    if grade.is_unknown() {
        return Err(SyndromeError::UnknownGrade);
    }
    let mut charges: smallvec::SmallVec<[AnyonCharge; 2]> = smallvec::SmallVec::new();
    let elems: Vec<&PauliGrade> = match grade {
        GradeSet::Single(g) => vec![g],
        GradeSet::Mixed(gs) => gs.iter().collect(),
    };

    for g in elems {
        let single_charge = synth_grade_syndrome(catalog, theory, g, y_rep)?;
        if !charges.contains(&single_charge) {
            charges.push(single_charge);
        }
    }

    Ok(if charges.is_empty() {
        ChargeSet::trivial()
    } else if charges.len() == 1 {
        ChargeSet::Single(charges.pop().unwrap())
    } else {
        ChargeSet::Mixed(charges)
    })
}

fn synth_grade_syndrome<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    g: &PauliGrade,
    y_rep: i32,
) -> Result<AnyonCharge, NonUniqueFusion> {
    AnyonCharge::from_terms(theory, syndrome_hits(catalog, g, y_rep))
}

/// The stabilizer instances that `g`, placed at row `y_rep`, anticommutes with: one
/// `("family@(sx,y)", excitation)` entry per violated stabilizer, before any fusion.
/// Which stabilizers are violated does not depend on the anyon theory.
pub fn syndrome_hits(
    catalog: &StabilizerCatalog,
    g: &PauliGrade,
    y_rep: i32,
) -> Vec<(SmolStr, AnyonId)> {
    if g.is_identity() || catalog.families.is_empty() {
        return Vec::new();
    }

    // Shift `g` factors into patch coordinates centered at `(0, y_rep)`.
    let g_abs: BTreeMap<(i64, i64, SmolStr), PauliAxis> = g
        .factors
        .iter()
        .map(|((off, sub), &ax)| {
            (
                (
                    i64::from(off.0[0]),
                    i64::from(off.0[1]) + i64::from(y_rep),
                    sub.clone(),
                ),
                ax,
            )
        })
        .collect();

    let mut hits: Vec<(SmolStr, AnyonId)> = Vec::new();
    for fam in &catalog.families {
        for y_inst in fam.y_domain.y_rows(catalog.ref_height_w) {
            let Some(tmpl) = catalog.template_for_y(fam, y_inst) else {
                continue;
            };
            // Find candidate horizontal shifts `sx` where `tmpl` overlaps `g_abs`.
            let mut candidate_sx = BTreeSet::new();
            for (tx, ty, t_sub) in tmpl
                .factors
                .keys()
                .map(|(o, s)| (i64::from(o.0[0]), i64::from(o.0[1]), s))
            {
                let target_y = i64::from(y_inst) + ty;
                for (gx, gy, g_sub) in g_abs.keys() {
                    if *gy == target_y && g_sub == t_sub {
                        candidate_sx.insert(*gx - tx);
                    }
                }
            }
            for sx in candidate_sx {
                let mut anticomm = 0u32;
                for ((off, t_sub), &t_ax) in &tmpl.factors {
                    let key = (
                        sx + i64::from(off.0[0]),
                        i64::from(y_inst) + i64::from(off.0[1]),
                        t_sub.clone(),
                    );
                    if let Some(&g_ax) = g_abs.get(&key)
                        && g_ax != t_ax
                    {
                        anticomm += 1;
                    }
                }
                if anticomm % 2 == 1 {
                    let pos = SmolStr::new(format!("{}@({sx},{y_inst})", fam.family));
                    hits.push((pos, fam.excitation));
                }
            }
        }
    }

    hits
}

/// Which vertical layers of a stabilizer family remain conserved by a Hamiltonian.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConservedLayerMask {
    All,
    InteriorOnly {
        conserved_y: Vec<i32>,
        /// Layers not shown conserved: broken by a term (see
        /// [`ConservedFamily::broken_by`]) or left undecided by one
        /// ([`ConservedFamily::undecided_by`]).
        unconserved_y: Vec<i32>,
    },
    None,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConservedFamily {
    pub family: SmolStr,
    pub conserved_all_layers: bool,
    pub mask: ConservedLayerMask,
    /// `(row, term)` pairs whose syndrome is demonstrated nonzero on that layer.
    pub broken_by: Vec<(i32, SmolStr)>,
    /// `(row, term)` pairs for terms of undecided grade: the layer is not claimed conserved,
    /// but the term is not a witness that it is broken.
    pub undecided_by: Vec<(i32, SmolStr)>,
}

impl ConservedFamily {
    pub fn decision(&self) -> ClaimDecision {
        if !self.broken_by.is_empty() {
            Err(ClaimFailure::Refuted(DiagCode::E0320))
        } else if !self.conserved_all_layers {
            Err(ClaimFailure::Undecided(ClaimCause::ExchangePhase))
        } else {
            Ok(())
        }
    }
}

/// Conserved stabilizer summary `Cons(H)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConservedSet {
    pub entries: Vec<ConservedFamily>,
}

impl ConservedSet {
    pub fn get(&self, family: &str) -> Option<&ConservedFamily> {
        self.entries.iter().find(|e| {
            e.family == family
                || e.family.split('_').next() == Some(family)
                || family.split('_').next() == Some(e.family.as_str())
        })
    }
}

/// One Hamiltonian term entry supplied to `compute_conserved` / `check_conserves`.
#[derive(Debug, Clone)]
pub struct TermCheckEntry<'a> {
    pub name: &'a str,
    pub op: &'a OpTy,
    pub valid_regions: &'a [RegionClassId],
}

/// Compute `Cons(H)`: for each stabilizer family in `catalog`, determine which layers commute
/// with EVERY Hamiltonian term across all its active regions.
pub fn compute_conserved<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    terms: &[TermCheckEntry<'_>],
) -> ConservedSet {
    let row_terms: Vec<RowTerm<'_>> = terms
        .iter()
        .map(|term| {
            let regions: Vec<RegionClassId> = if term.valid_regions.is_empty() {
                vec![term.op.supp.region]
            } else {
                term.valid_regions.to_vec()
            };
            // The term acts on every row of each of its region classes, so its syndrome is
            // evaluated on all of them, not only on the class representative.
            let mut rows: Vec<i32> = Vec::new();
            for reg in regions {
                let mut class_rows = catalog.rows_of_region(reg);
                if class_rows.is_empty() {
                    class_rows.push(catalog.region_rep_y.get(&reg).copied().unwrap_or(1));
                }
                for y in class_rows {
                    if !rows.contains(&y) {
                        rows.push(y);
                    }
                }
            }
            RowTerm {
                name: term.name,
                grade: &term.op.reps.pauli,
                rows,
            }
        })
        .collect();
    compute_conserved_rows(catalog, theory, &row_terms)
}

/// One Hamiltonian term together with every row of the reference strip it acts on.
#[derive(Debug, Clone)]
pub struct RowTerm<'a> {
    pub name: &'a str,
    pub grade: &'a GradeSet,
    pub rows: Vec<i32>,
}

/// Row-resolved form of [`compute_conserved`]: each term lists explicitly the rows it acts on.
pub fn compute_conserved_rows<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    _theory: &T,
    terms: &[RowTerm<'_>],
) -> ConservedSet {
    let mut entries = Vec::with_capacity(catalog.families.len());

    // Broken `(family, y)` -> violating term names.
    let mut broken_map: BTreeMap<(SmolStr, i32), Vec<SmolStr>> = BTreeMap::new();
    // `(family, y)` -> terms of undecided grade that may break it.
    let mut undecided_map: BTreeMap<(SmolStr, i32), Vec<SmolStr>> = BTreeMap::new();
    for term in terms {
        // A term of unknown grade may break any stabilizer, so no layer is claimed conserved;
        // it is recorded as undecided rather than as a demonstrated violation.
        if term.grade.is_unknown() {
            let tname = SmolStr::new(term.name);
            for fam in &catalog.families {
                for y in fam.y_domain.y_rows(catalog.ref_height_w) {
                    let list = undecided_map.entry((fam.family.clone(), y)).or_default();
                    if !list.contains(&tname) {
                        list.push(tname.clone());
                    }
                }
            }
            continue;
        }
        for &row in &term.rows {
            // Only which stabilizers are violated matters here, not the fused charge.
            let elems: Vec<&PauliGrade> = match term.grade {
                GradeSet::Single(g) => vec![g],
                GradeSet::Mixed(gs) => gs.iter().collect(),
            };
            for g in elems {
                for (pos, _) in &syndrome_hits(catalog, g, row) {
                    if let Some((fam_name, y)) = parse_syndrome_pos(pos) {
                        let list = broken_map.entry((SmolStr::new(fam_name), y)).or_default();
                        let tname = SmolStr::new(term.name);
                        if !list.contains(&tname) {
                            list.push(tname);
                        }
                    }
                }
            }
        }
    }

    for fam in &catalog.families {
        let rows = fam.y_domain.y_rows(catalog.ref_height_w);
        let mut conserved_y = Vec::new();
        let mut unconserved_y = Vec::new();
        let mut broken_by = Vec::new();
        let mut undecided_by = Vec::new();
        for &y in &rows {
            let key = (fam.family.clone(), y);
            let violators = broken_map.get(&key);
            let undecided = undecided_map.get(&key);
            if violators.is_none() && undecided.is_none() {
                conserved_y.push(y);
                continue;
            }
            unconserved_y.push(y);
            broken_by.extend(violators.into_iter().flatten().map(|v| (y, v.clone())));
            undecided_by.extend(undecided.into_iter().flatten().map(|v| (y, v.clone())));
        }
        let conserved_all_layers = unconserved_y.is_empty();
        let mask = if conserved_all_layers {
            ConservedLayerMask::All
        } else if conserved_y.is_empty() {
            ConservedLayerMask::None
        } else {
            ConservedLayerMask::InteriorOnly {
                conserved_y,
                unconserved_y,
            }
        };
        entries.push(ConservedFamily {
            family: fam.family.clone(),
            conserved_all_layers,
            mask,
            broken_by,
            undecided_by,
        });
    }

    ConservedSet { entries }
}

fn parse_syndrome_pos(pos: &str) -> Option<(&str, i32)> {
    let (fam, coords) = pos.split_once("@(")?;
    let coords = coords.strip_suffix(')')?;
    let (_, y_str) = coords.split_once(',')?;
    let y = y_str.parse::<i32>().ok()?;
    Some((fam, y))
}

/// Check `claim H conserves S₁, S₂, ...` against `Cons(H)`, emitting `E0320` on violation.
pub fn check_conserves<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    terms: &[TermCheckEntry<'_>],
    declared: &[SmolStr],
    span: Span,
) -> Result<ConservedSet, Vec<Diagnostic>> {
    let cons = compute_conserved(catalog, theory, terms);
    diagnose_conserves(&cons, declared, span)?;
    Ok(cons)
}

/// Compare declared conserved quantities against an already computed `Cons(H)`.
pub fn diagnose_conserves(
    cons: &ConservedSet,
    declared: &[SmolStr],
    span: Span,
) -> Result<(), Vec<Diagnostic>> {
    let mut diags = Vec::new();
    for decl in declared {
        match cons.get(decl.as_str()) {
            None => {
                diags.push(
                    ClaimFailure::Undecided(ClaimCause::MissingInput).diagnostic(format!("claimed conserved quantity `{decl}` is not a registered stabilizer/symmetry"),
                    )
                    .with_primary_label(span, format!("unknown conserved charge `{decl}`")),
                );
            }
            Some(entry) => {
                let Err(failure) = entry.decision() else {
                    continue;
                };
                let list = |pairs: &[(i32, SmolStr)]| -> Vec<String> {
                    pairs
                        .iter()
                        .map(|(y, t)| format!("`{t}` at layer y={y}"))
                        .collect()
                };
                let violators = list(&entry.broken_by);
                let undecided = list(&entry.undecided_by);
                let diag = if matches!(failure, ClaimFailure::Undecided(_)) {
                    failure
                        .diagnostic(format!(
                            "claimed conserved stabilizer `{decl}` cannot be shown conserved"
                        ))
                        .with_primary_label(
                            span,
                            format!(
                                "commutation of `{decl}` with {} is undecided",
                                undecided.join(", ")
                            ),
                        )
                        .with_reasoning(
                            "Conserves",
                            Some(span),
                            format!(
                                "Cons(H) does not contain `{decl}`: the grade of {} is undecided",
                                undecided.join("; ")
                            ),
                        )
                } else {
                    let mut why =
                        format!("Cons(H) excludes `{decl}` due to {}", violators.join("; "));
                    if !undecided.is_empty() {
                        why.push_str(&format!("; undecided: {}", undecided.join("; ")));
                    }
                    failure
                        .diagnostic(format!(
                            "claimed conserved stabilizer `{decl}` is broken by Hamiltonian terms"
                        ))
                        .with_primary_label(
                            span,
                            format!("`{decl}` does not commute with {}", violators.join(", ")),
                        )
                        .with_reasoning("Conserves", Some(span), why)
                };
                diags.push(diag);
            }
        }
    }
    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

/// Explicit anyon-string annotation for `T-Braid` checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringAnnotation {
    pub anyon: AnyonId,
    pub crossing_number: i32,
}

/// `T-Braid`: verify mutual braiding $M(\alpha, \beta)^k$ matches the Pauli symplectic bicharacter
/// $\varepsilon(g_a, g_b)$, emitting `E0340` on discrepancy.
pub fn check_braid_consistency<T: AnyonTheory>(
    theory: &T,
    grade_a: &PauliGrade,
    ann_a: &StringAnnotation,
    grade_b: &PauliGrade,
    ann_b: &StringAnnotation,
    span: Span,
) -> Result<(), Diagnostic> {
    let actual = PauliGrading::comm_factor(grade_a, grade_b);
    let k = ann_a.crossing_number * ann_b.crossing_number;
    let mutual = theory.mutual(ann_a.anyon, ann_b.anyon).pow(k);
    let predicted = mutual.as_z4_phase();
    if predicted != Some(actual) {
        return Err(Diagnostic::error(
            DiagCode::E0340,
            format!(
                "braiding phase mismatch: string annotations ({}, {}) with crossing {k} predict {mutual}, but symplectic bicharacter gives {actual}",
                theory.anyon_name(ann_a.anyon),
                theory.anyon_name(ann_b.anyon),
            ),
        )
        .with_primary_label(span, "T-Braid inconsistency")
        .with_reasoning(
            "T-Braid",
            Some(span),
            format!(
                "M({}, {})^{k} = {mutual} disagrees with Pauli commutation phase ε = {actual}",
                theory.anyon_name(ann_a.anyon),
                theory.anyon_name(ann_b.anyon),
            ),
        ));
    }
    Ok(())
}

/// Automatic `T-Braid` cross-check between a stabilizer family (probing `dual_probe` around
/// excitations of type `excitation`) and an operator `op_grade` placed at `op_region`.
pub fn check_syndrome_braiding<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    fam: &StabilizerFamilySpec,
    op_grade: &PauliGrade,
    op_region: RegionClassId,
    span: Span,
) -> Result<(), Diagnostic> {
    let Some(probe) = fam.dual_probe else {
        return Ok(());
    };
    let y_rep = catalog.region_rep_y.get(&op_region).copied().unwrap_or(1);
    let hits = syndrome_hits(catalog, op_grade, y_rep);
    let prefix = format!("{}@(", fam.family);
    let count = hits
        .iter()
        .filter(|(pos, id)| pos.starts_with(&prefix) && *id == fam.excitation)
        .count();
    if count == 0 {
        return Ok(());
    }
    // Each single excitation at a stabilizer corresponds to crossing 1 with the stabilizer's dual loop.
    let mutual = theory.mutual(probe, fam.excitation);
    if mutual.as_z4_phase() != Some(Phase::MinusOne) {
        return Err(Diagnostic::error(
            DiagCode::E0340,
            format!(
                "stabilizer `{}` probes excitation `{}` via dual loop `{}`, but M({}, {}) = {mutual} ≠ -1",
                fam.family,
                theory.anyon_name(fam.excitation),
                theory.anyon_name(probe),
                theory.anyon_name(probe),
                theory.anyon_name(fam.excitation),
            ),
        )
        .with_primary_label(span, "T-Braid dual-probe mismatch"));
    }
    Ok(())
}

// =============================================================================
// Real `T-Bdy` Stabilizer Centralizer Quotient Space Solver
// =============================================================================

/// An active fixed-point stabilizer family at parameter point `θ`.
#[derive(Debug, Clone)]
pub struct ActivePatchTerm {
    pub family: SmolStr,
    pub templates_by_region: BTreeMap<RegionClassId, PauliGrade>,
    pub y_domain: YDomain,
}

/// Finite boundary strip patch specification for real `T-Bdy` verification.
#[derive(Debug, Clone)]
pub struct BoundaryPatchSpec {
    pub boundary_name: SmolStr,
    pub is_top: bool,
    pub n_cells_x: i32,
    pub height_w: i32,
    pub bottom_region: RegionClassId,
    pub top_region: RegionClassId,
    pub bulk_region: RegionClassId,
    pub active_terms: Vec<ActivePatchTerm>,
    /// Interior bulk anchor stabilizers (e.g. `A_{(0,1)}` -> `e`, `B_{(0,1)}` -> `m`).
    pub anchor_stabilizers: Vec<(PauliGrade, AnyonId)>,
    /// Qubit sites belonging exclusively to the opposite boundary (excluded from $\mathcal{Q}_{\text{patch}}$).
    pub excluded_opposite_sites: Vec<(i32, i32, SmolStr)>,
}

type PatchPauli = BTreeMap<(i32, i32, SmolStr), PauliAxis>;

pub struct CondensationClaim<'a, T> {
    theory: &'a T,
    declared: &'a AnyonSubgroup,
    span: Span,
}

impl<'a, T: TopoTheory> CondensationClaim<'a, T> {
    pub fn new(theory: &'a T, declared: &'a AnyonSubgroup, span: Span) -> Result<Self, Diagnostic> {
        theory.verify_lagrangian(declared, span)?;
        Ok(Self {
            theory,
            declared,
            span,
        })
    }
}

/// Verify `claim ∂ condenses L at θ` by constructing the finite boundary strip patch,
/// solving $\ker(H_{\text{zero}}) \subseteq \mathbb{F}_2^{2|\mathcal{Q}_{\text{patch}}|}$
/// for endpoint-string operators commuting with all boundary and bulk stabilizers away from
/// the interior anchor, projecting onto the anchor syndrome space to derive $L_{\text{derived}}$,
/// verifying Lagrangian conditions (`E0360`), and checking $L_{\text{derived}} == L_{\text{declared}}$ (`E0311`).
pub fn verify_boundary_condensation<T: TopoTheory>(
    claim: CondensationClaim<'_, T>,
    patch: &BoundaryPatchSpec,
) -> Result<AnyonSubgroup, Vec<Diagnostic>> {
    let CondensationClaim {
        theory,
        declared,
        span,
    } = claim;

    // The derivation below is 𝔽₂ symplectic algebra: it stands for a ℤ₂ stabilizer
    // code only, whose anyons all fuse uniquely and are their own antiparticles.
    let anyons = theory.anyons();
    let z2_code = anyons.iter().all(|&a| {
        anyons.iter().all(|&b| {
            theory
                .fuse(a, b)
                .unique()
                .is_some_and(|ab| a != b || ab == AnyonId(0))
        })
    });
    if !z2_code {
        return Err(vec![
            Diagnostic::error(
                DiagCode::E0360,
                format!(
                    "T-Bdy derives the condensate of `{}` over 𝔽₂, which needs a ℤ₂ stabilizer code",
                    patch.boundary_name
                ),
            )
            .with_primary_label(span, "the topological theory is not a ℤ₂ code")
            .with_reasoning(
                "T-Bdy",
                Some(span),
                "some anyon fuses in more than one channel or is not its own antiparticle, so the stabilizer centralizer is not an 𝔽₂ null space".to_string(),
            ),
        ]);
    }

    let nx = patch.n_cells_x;
    let w = patch.height_w;
    validate_patch_geometry(patch, span)?;

    // 1. Instantiate all active stabilizer terms on the periodic-x, open-y strip patch.
    let mut instantiated: Vec<(SmolStr, PatchPauli)> = Vec::new();
    for term in &patch.active_terms {
        for y_inst in term.y_domain.y_rows(w) {
            let reg = if y_inst == 0 {
                patch.bottom_region
            } else if y_inst == w {
                patch.top_region
            } else {
                patch.bulk_region
            };
            let tmpl = term
                .templates_by_region
                .get(&reg)
                .or_else(|| match term.y_domain {
                    YDomain::VertexRows | YDomain::PlaquetteRows => {
                        term.templates_by_region.get(&patch.bulk_region)
                    }
                    YDomain::SingleRow { .. } | YDomain::ExplicitY(_) => {
                        if term.templates_by_region.len() == 1 {
                            term.templates_by_region.values().next()
                        } else {
                            None
                        }
                    }
                });
            let Some(tmpl) = tmpl else { continue };
            for x in 0..nx {
                let mut map: PatchPauli = BTreeMap::new();
                for ((off, sub), &ax) in &tmpl.factors {
                    let qx = (i64::from(x) + i64::from(off.0[0])).rem_euclid(i64::from(nx)) as i32;
                    let qy_i64 = i64::from(y_inst) + i64::from(off.0[1]);
                    if qy_i64 < 0 || qy_i64 > i64::from(w) {
                        return Err(vec![
                            Diagnostic::error(
                                DiagCode::E0201,
                                format!(
                                    "stabilizer `{}` at row y={y_inst} indexes site `{sub}` at row {qy_i64}, beyond the open boundary of `{}`",
                                    term.family, patch.boundary_name
                                ),
                            )
                            .with_primary_label(span, "index crosses an open boundary")
                            .with_help(
                                "give this stabilizer a boundary-specific template for the rows next to the boundary",
                            ),
                        ]);
                    }
                    let qy = qy_i64 as i32;
                    let key = (qx, qy, sub.clone());
                    if let Some(prev) = map.get(&key).copied() {
                        if let Some(prod) = prev.mul(ax).1 {
                            map.insert(key, prod);
                        } else {
                            map.remove(&key);
                        }
                    } else {
                        map.insert(key, ax);
                    }
                }
                if !map.is_empty() {
                    instantiated
                        .push((SmolStr::new(format!("{}@({x},{y_inst})", term.family)), map));
                }
            }
        }
    }

    if instantiated.is_empty() {
        return Err(vec![
            Diagnostic::error(
                DiagCode::E0360,
                format!(
                    "no active stabilizers at fixed point for boundary `{}` (gapless boundary)",
                    patch.boundary_name
                ),
            )
            .with_primary_label(span, "no active stabilizers at fixed point"),
        ]);
    }

    // 2. Check pairwise commutativity of all active stabilizers on the full patch.
    for i in 0..instantiated.len() {
        for j in (i + 1)..instantiated.len() {
            if !patch_commutes(&instantiated[i].1, &instantiated[j].1) {
                return Err(vec![
                    Diagnostic::error(
                        DiagCode::E0311,
                        format!(
                            "terms `{}` and `{}` do not commute at the claimed fixed point for `{}`",
                            instantiated[i].0, instantiated[j].0, patch.boundary_name
                        ),
                    )
                    .with_primary_label(span, "parameter point is not a commuting stabilizer fixed point")
                    .with_reasoning(
                        "T-Bdy",
                        Some(span),
                        format!(
                            "active fixed-point terms `{}` and `{}` anticommute",
                            instantiated[i].0, instantiated[j].0
                        ),
                    ),
                ]);
            }
        }
    }

    // 3. Build anchor stabilizer maps (already in absolute patch coordinates).
    let mut anchors: Vec<(PatchPauli, AnyonId)> = Vec::new();
    for (g, id) in &patch.anchor_stabilizers {
        let mut map: PatchPauli = BTreeMap::new();
        for ((off, sub), &ax) in &g.factors {
            let qy = off.0[1];
            if qy < 0 || qy > w {
                return Err(vec![
                    Diagnostic::error(
                        DiagCode::E0201,
                        format!(
                            "bulk anchor stabilizer indexes site `{sub}` at row {qy}, beyond the open boundary of `{}`",
                            patch.boundary_name
                        ),
                    )
                    .with_primary_label(span, "index crosses an open boundary"),
                ]);
            }
            map.insert((off.0[0].rem_euclid(nx), qy, sub.clone()), ax);
        }
        // Each anchor must be one of the stabilizers active at the fixed point; otherwise the
        // bulk is not in the claimed topological phase and its syndrome carries no anyon label.
        if !instantiated.iter().any(|(_, st)| *st == map) {
            return Err(vec![
                Diagnostic::error(
                    DiagCode::E0360,
                    format!(
                        "bulk stabilizer detecting `{}` is not active at the claimed fixed point for `{}`",
                        theory.anyon_name(*id),
                        patch.boundary_name
                    ),
                )
                .with_primary_label(span, "bulk is not at a gapped stabilizer fixed point"),
            ]);
        }
        anchors.push((map, *id));
    }

    // 4. Collect Q_patch = all patch qubits minus excluded opposite-boundary qubits.
    let excluded: BTreeSet<(i32, i32, SmolStr)> = patch
        .excluded_opposite_sites
        .iter()
        .map(|(x, y, s)| (x.rem_euclid(nx), *y, s.clone()))
        .collect();

    let mut qubits_set: BTreeSet<(i32, i32, SmolStr)> = BTreeSet::new();
    for (_, st) in &instantiated {
        for k in st.keys() {
            if !excluded.contains(k) {
                qubits_set.insert(k.clone());
            }
        }
    }
    for (st, _) in &anchors {
        for k in st.keys() {
            if !excluded.contains(k) {
                qubits_set.insert(k.clone());
            }
        }
    }
    let qubits: Vec<(i32, i32, SmolStr)> = qubits_set.into_iter().collect();
    let n_q = qubits.len();
    if n_q == 0 {
        return Err(vec![
            Diagnostic::error(DiagCode::E0360, "empty patch qubit support in T-Bdy")
                .with_primary_label(span, "empty qubit patch"),
        ]);
    }
    let qubit_index: BTreeMap<(i32, i32, SmolStr), usize> = qubits
        .iter()
        .enumerate()
        .map(|(idx, q)| (q.clone(), idx))
        .collect();

    // 5. Build H_zero dual rows over Q_patch for every instantiated stabilizer EXCEPT anchors.
    let n_bits = 2 * n_q;
    let mut h_zero_rows: Vec<BitVecRow> = Vec::new();
    for (_, st) in &instantiated {
        if anchors.iter().any(|(a, _)| a == st) {
            continue;
        }
        let row = encode_symplectic_dual(st, &qubit_index, n_q);
        if !row.is_zero() {
            h_zero_rows.push(row);
        }
    }

    // 6. Solve ker(H_zero) over F_2.
    let kernel_basis = f2_nullspace(&h_zero_rows, n_bits);

    // 7. Project kernel basis onto anchor syndrome space -> generate subgroup L_derived.
    let anchor_duals: Vec<(BitVecRow, AnyonId)> = anchors
        .iter()
        .map(|(a, id)| (encode_symplectic_dual(a, &qubit_index, n_q), *id))
        .collect();

    let mut generators: BTreeSet<AnyonId> = BTreeSet::new();
    generators.insert(AnyonId(0));
    for v in &kernel_basis {
        let mut charge = AnyonId(0);
        for (dual_a, anyon_id) in &anchor_duals {
            if v.dot_mod2(dual_a) == 1 {
                charge = if charge.0 == 0 {
                    *anyon_id
                } else {
                    // Unique for a ℤ₂ code, checked above.
                    let Some(fused) = theory.fuse(charge, *anyon_id).unique() else {
                        return Err(vec![
                            Diagnostic::error(
                                DiagCode::E0360,
                                "boundary anchors fuse in more than one channel in T-Bdy",
                            )
                            .with_primary_label(span, "no unique condensed charge"),
                        ]);
                    };
                    fused
                };
            }
        }
        generators.insert(charge);
    }

    // Close generators under fusion to obtain subgroup L_derived.
    let mut subgroup = generators;
    loop {
        let snapshot: Vec<AnyonId> = subgroup.iter().copied().collect();
        let before = subgroup.len();
        for &a in &snapshot {
            for &b in &snapshot {
                if let Some(ab) = theory.fuse(a, b).unique() {
                    subgroup.insert(ab);
                }
            }
        }
        if subgroup.len() == before {
            break;
        }
    }
    let l_derived = AnyonSubgroup::new(subgroup.into_iter().collect());

    // 8. Verify L_derived is Lagrangian (catches gapless / underconstrained boundaries with E0360).
    if l_derived != *declared
        && let Err(mut diag) = theory.verify_lagrangian(&l_derived, span)
    {
        diag = diag.with_reasoning(
            "T-Bdy",
            Some(span),
            format!(
                "stabilizer centralizer quotient on `{}` produced non-Lagrangian subgroup {}",
                patch.boundary_name,
                theory.format_subgroup(&l_derived)
            ),
        );
        return Err(vec![diag]);
    }

    // 9. Compare L_derived against declared subgroup (E0311 on mismatch).
    if l_derived != *declared {
        let derived_str = theory.format_subgroup(&l_derived);
        let declared_str = theory.format_subgroup(declared);
        return Err(vec![
            Diagnostic::error(
                DiagCode::E0311,
                "the fixed-point condensation claim disagrees with the stabilizer quotient",
            )
            .with_primary_label(
                span,
                format!(
                    "boundary `{}` centralizer quotient condenses {derived_str}, not {declared_str}",
                    patch.boundary_name
                ),
            )
            .with_reasoning(
                "T-Bdy",
                Some(span),
                format!(
                    "solved ker(H_zero) on {}x{} strip ({} qubits) and mapped anchor syndromes to {derived_str}",
                    nx, w, n_q
                ),
            )
            .with_help(format!("state the proven fixed-point subgroup {derived_str}")),
        ]);
    }

    Ok(l_derived)
}

/// Enforce the index rules on a boundary strip patch instead of
/// repairing the geometry: the periodic circumference must exceed twice the horizontal
/// support extent (otherwise a template wraps onto itself and distinct offsets can collapse
/// onto one site), and the open height must leave a bulk row between the two boundaries.
fn validate_patch_geometry(patch: &BoundaryPatchSpec, span: Span) -> Result<(), Vec<Diagnostic>> {
    let mut extent_x = 0i64;
    let mut extent_y = 0i64;
    let mut measure = |g: &PauliGrade| {
        let xs = g.factors.keys().map(|(off, _)| i64::from(off.0[0]));
        let ys = g.factors.keys().map(|(off, _)| i64::from(off.0[1]));
        if let (Some(lo), Some(hi)) = (xs.clone().min(), xs.max()) {
            extent_x = extent_x.max(hi - lo);
        }
        if let (Some(lo), Some(hi)) = (ys.clone().min(), ys.max()) {
            extent_y = extent_y.max(hi - lo);
        }
    };
    for term in &patch.active_terms {
        term.templates_by_region.values().for_each(&mut measure);
    }
    for (g, _) in &patch.anchor_stabilizers {
        measure(g);
    }

    let mut diags = Vec::new();
    if i64::from(patch.n_cells_x) < 1 || i64::from(patch.n_cells_x) <= 2 * extent_x {
        diags.push(
            Diagnostic::error(
                DiagCode::E0201,
                format!(
                    "boundary patch for `{}` has circumference {} but stabilizer supports span {} cells; a template would overlap itself",
                    patch.boundary_name, patch.n_cells_x, extent_x
                ),
            )
            .with_primary_label(span, "circumference too small for the support radius")
            .with_help(format!(
                "use a circumference of at least {}",
                2 * extent_x + 1
            )),
        );
    }
    if i64::from(patch.height_w) < 1 || i64::from(patch.height_w) <= 2 * extent_y {
        diags.push(
            Diagnostic::error(
                DiagCode::E0201,
                format!(
                    "boundary patch for `{}` has height {} but stabilizer supports span {} rows; the two boundaries are not separated by a bulk row",
                    patch.boundary_name, patch.height_w, extent_y
                ),
            )
            .with_primary_label(span, "height too small for the support radius")
            .with_help(format!("use a height of at least {}", 2 * extent_y + 1)),
        );
    }
    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

/// `T-Ham` boundary net-charge absorption check:
/// - In bulk (no condensed boundary registered for `op.supp.region`): net charge must be trivial (`1`).
/// - On a boundary region with proven condensed subgroup `L`: net charge must belong to `L`.
pub fn check_boundary_charge_absorption<T: AnyonTheory>(
    catalog: &StabilizerCatalog,
    theory: &T,
    term_name: &str,
    op: &OpTy,
    span: Span,
) -> Result<(), Diagnostic> {
    // A non-abelian charge is a direct sum of channels: every channel must be absorbed.
    let nets = op.reps.anyon.net_charges(theory);
    if let Some(condensed) = catalog.condensed_boundaries.get(&op.supp.region) {
        for q in nets {
            if !condensed.contains(q) {
                return Err(Diagnostic::error(
                    DiagCode::E0311,
                    format!(
                        "boundary term `{term_name}` leaves unabsorbed topological charge `{}` outside condensed subgroup {}",
                        theory.anyon_name(q),
                        theory.format_subgroup(condensed)
                    ),
                )
                .with_primary_label(span, "unabsorbed boundary anyon charge")
                .with_reasoning(
                    "T-Ham",
                    Some(span),
                    format!(
                        "charge `{}` is not in proven boundary condensate {}",
                        theory.anyon_name(q),
                        theory.format_subgroup(condensed)
                    ),
                ));
            }
        }
    } else {
        let on_boundary = catalog.bottom_region == Some(op.supp.region)
            || catalog.top_region == Some(op.supp.region);
        for q in nets {
            if q.0 != 0 && on_boundary {
                return Err(Diagnostic::error(
                    DiagCode::E0311,
                    format!(
                        "boundary term `{term_name}` creates net anyon charge `{}`, but no condensation is proven for its boundary",
                        theory.anyon_name(q)
                    ),
                )
                .with_primary_label(span, "unabsorbed boundary anyon charge")
                .with_reasoning(
                    "T-Ham",
                    Some(span),
                    format!(
                        "no `claim ∂ condenses L at θ` succeeded for region {:?}, so charge `{}` cannot be absorbed",
                        op.supp.region,
                        theory.anyon_name(q)
                    ),
                )
                .with_help("add a `claim <boundary> condenses {…} at <fixed point>` that the compiler can verify"));
            }
            if q.0 != 0 {
                return Err(Diagnostic::error(
                    DiagCode::E0311,
                    format!(
                        "bulk term `{term_name}` creates uncompensated net anyon charge `{}`",
                        theory.anyon_name(q)
                    ),
                )
                .with_primary_label(span, "non-trivial net charge in bulk")
                .with_reasoning(
                    "T-Ham",
                    Some(span),
                    format!(
                        "bulk region {:?} has no condensed boundary to absorb net charge `{}`",
                        op.supp.region,
                        theory.anyon_name(q)
                    ),
                ));
            }
        }
    }
    Ok(())
}

// =============================================================================
// Self-contained F_2 symplectic bit-vector & RREF nullspace engine
// =============================================================================

fn patch_commutes(a: &PatchPauli, b: &PatchPauli) -> bool {
    let mut anticomm = 0u32;
    for (site, &ax_a) in a {
        if let Some(&ax_b) = b.get(site)
            && ax_a != ax_b
        {
            anticomm += 1;
        }
    }
    anticomm.is_multiple_of(2)
}

#[derive(Debug, Clone)]
struct BitVecRow {
    words: Vec<u64>,
}

impl BitVecRow {
    fn zeros(n_bits: usize) -> Self {
        let n_words = n_bits.div_ceil(64).max(1);
        Self {
            words: vec![0u64; n_words],
        }
    }

    #[inline]
    fn get(&self, bit: usize) -> u8 {
        ((self.words[bit >> 6] >> (bit & 63)) & 1) as u8
    }

    #[inline]
    fn set(&mut self, bit: usize) {
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }

    fn xor_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a ^= b;
        }
    }

    fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    fn dot_mod2(&self, other: &Self) -> u8 {
        let mut parity = 0u32;
        for (&a, &b) in self.words.iter().zip(&other.words) {
            parity ^= (a & b).count_ones() & 1;
        }
        parity as u8
    }
}

/// Encode stabilizer `st` as its $2n$-bit symplectic dual row `[z_0..z_{n-1} | x_0..x_{n-1}]`
/// so that `dot_mod2(v, dual(S)) = ω(v, S)`.
fn encode_symplectic_dual(
    st: &PatchPauli,
    qubit_index: &BTreeMap<(i32, i32, SmolStr), usize>,
    n_q: usize,
) -> BitVecRow {
    let mut row = BitVecRow::zeros(2 * n_q);
    for (site, &ax) in st {
        let Some(&q) = qubit_index.get(site) else {
            continue;
        };
        let (has_x, has_z) = match ax {
            PauliAxis::X => (true, false),
            PauliAxis::Z => (false, true),
            PauliAxis::Y => (true, true),
        };
        if has_z {
            // z_q goes into first half [0..n_q) to pair with x_q of operator v
            row.set(q);
        }
        if has_x {
            // x_q goes into second half [n_q..2*n_q) to pair with z_q of operator v
            row.set(n_q + q);
        }
    }
    row
}

/// Compute an exact basis of $\ker(H) \subseteq \mathbb{F}_2^{n_{\text{bits}}}$ via $\mathbb{F}_2$ RREF.
fn f2_nullspace(rows: &[BitVecRow], n_bits: usize) -> Vec<BitVecRow> {
    let mut mat = rows.to_vec();
    let mut pivots: Vec<(usize, usize)> = Vec::new(); // (row_idx, pivot_col)
    let mut r = 0usize;

    for col in 0..n_bits {
        if r >= mat.len() {
            break;
        }
        let Some(piv_rel) = (r..mat.len()).find(|&rr| mat[rr].get(col) == 1) else {
            continue;
        };
        mat.swap(r, piv_rel);
        let piv_row = mat[r].clone();
        for (rr, row) in mat.iter_mut().enumerate() {
            if rr != r && row.get(col) == 1 {
                row.xor_assign(&piv_row);
            }
        }
        pivots.push((r, col));
        r += 1;
    }

    let mut is_pivot_col = vec![false; n_bits];
    for &(_, c) in &pivots {
        is_pivot_col[c] = true;
    }

    let mut basis = Vec::new();
    // The index addresses the pivot table and the bit columns.
    for (free_col, &is_pivot) in is_pivot_col.iter().enumerate() {
        if is_pivot {
            continue;
        }
        let mut v = BitVecRow::zeros(n_bits);
        v.set(free_col);
        for &(row_idx, piv_col) in &pivots {
            if mat[row_idx].get(free_col) == 1 {
                v.set(piv_col);
            }
        }
        basis.push(v);
    }
    basis
}

#[cfg(test)]
mod tests {
    use weyl_group::{AbelianDouble, FinGroup};

    use super::*;

    fn check_patch<T: TopoTheory>(
        theory: &T,
        patch: &BoundaryPatchSpec,
        declared: &AnyonSubgroup,
    ) -> Result<AnyonSubgroup, Vec<Diagnostic>> {
        let claim = CondensationClaim::new(theory, declared, Span::dummy()).map_err(|e| vec![e])?;
        verify_boundary_condensation(claim, patch)
    }
    use crate::traits::AbelianTopoTheory;
    use crate::ty::{AlgId, CellOffset, Herm, StrictIndices, SuppTemplate};

    fn z2_toric_catalog_and_theory() -> (AbelianTopoTheory, StabilizerCatalog) {
        let theory = AbelianTopoTheory::z2();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();

        let star_bottom = PauliGrade {
            factors: BTreeMap::from([
                ((CellOffset::new(0, 0), SmolStr::new("d")), PauliAxis::X),
                ((CellOffset::new(0, 0), SmolStr::new("h")), PauliAxis::X),
                ((CellOffset::new(-1, 0), SmolStr::new("h")), PauliAxis::X),
                ((CellOffset::new(0, 0), SmolStr::new("u")), PauliAxis::X),
            ]),
        };
        let star_bulk = PauliGrade {
            factors: BTreeMap::from([
                ((CellOffset::new(0, -1), SmolStr::new("u")), PauliAxis::X),
                ((CellOffset::new(0, 0), SmolStr::new("h")), PauliAxis::X),
                ((CellOffset::new(-1, 0), SmolStr::new("h")), PauliAxis::X),
                ((CellOffset::new(0, 0), SmolStr::new("u")), PauliAxis::X),
            ]),
        };
        let star_top = PauliGrade {
            factors: BTreeMap::from([
                ((CellOffset::new(0, -1), SmolStr::new("u")), PauliAxis::X),
                ((CellOffset::new(0, 0), SmolStr::new("h")), PauliAxis::X),
                ((CellOffset::new(-1, 0), SmolStr::new("h")), PauliAxis::X),
            ]),
        };
        let plaquette = PauliGrade {
            factors: BTreeMap::from([
                ((CellOffset::new(0, 0), SmolStr::new("h")), PauliAxis::Z),
                ((CellOffset::new(0, 0), SmolStr::new("u")), PauliAxis::Z),
                ((CellOffset::new(0, 1), SmolStr::new("h")), PauliAxis::Z),
                ((CellOffset::new(1, 0), SmolStr::new("u")), PauliAxis::Z),
            ]),
        };
        let p_i = PauliGrade {
            factors: BTreeMap::from([
                ((CellOffset::new(0, 0), SmolStr::new("d")), PauliAxis::Z),
                ((CellOffset::new(0, 0), SmolStr::new("h")), PauliAxis::Z),
                ((CellOffset::new(1, 0), SmolStr::new("d")), PauliAxis::Z),
            ]),
        };

        let mut catalog = StabilizerCatalog::new(3);
        catalog.region_rep_y.insert(RegionClassId(0), 1);
        catalog.region_rep_y.insert(RegionClassId(1), 0);
        catalog.region_rep_y.insert(RegionClassId(2), 3);
        catalog.bottom_region = Some(RegionClassId(1));
        catalog.top_region = Some(RegionClassId(2));

        catalog.families = vec![
            StabilizerFamilySpec {
                family: SmolStr::new("A_v"),
                templates_by_region: BTreeMap::from([
                    (RegionClassId(0), star_bulk),
                    (RegionClassId(1), star_bottom),
                    (RegionClassId(2), star_top),
                ]),
                y_domain: YDomain::VertexRows,
                excitation: e,
                dual_probe: Some(m),
            },
            StabilizerFamilySpec {
                family: SmolStr::new("B_p"),
                templates_by_region: BTreeMap::from([(RegionClassId(0), plaquette)]),
                y_domain: YDomain::PlaquetteRows,
                excitation: m,
                dual_probe: Some(e),
            },
            StabilizerFamilySpec {
                family: SmolStr::new("P_i"),
                templates_by_region: BTreeMap::from([(RegionClassId(1), p_i)]),
                y_domain: YDomain::SingleRow { at_top: false },
                excitation: m,
                dual_probe: Some(e),
            },
        ];
        (theory, catalog)
    }

    #[test]
    fn a_term_of_unknown_grade_conserves_no_stabilizer() {
        let (theory, catalog) = z2_toric_catalog_and_theory();
        let unknown = GradeSet::unknown();
        let terms = [RowTerm {
            name: "K",
            grade: &unknown,
            rows: vec![1],
        }];
        let cons = compute_conserved_rows(&catalog, &theory, &terms);
        for fam in &cons.entries {
            assert_eq!(fam.mask, ConservedLayerMask::None, "{fam:?}");
            // The undecided term is not cited as a witness that the family is broken.
            assert!(fam.broken_by.is_empty(), "{fam:?}");
            assert!(fam.undecided_by.iter().all(|(_, t)| t == "K"), "{fam:?}");
        }
        let err = diagnose_conserves(&cons, &[SmolStr::new("A_v")], Span::dummy()).unwrap_err();
        let text = format!("{err:?}");
        assert!(text.contains("cannot be shown conserved"), "{text}");
        assert!(!text.contains("broken by"), "{text}");
    }

    fn build_patch_from_catalog(
        theory: &AbelianTopoTheory,
        catalog: &StabilizerCatalog,
        boundary_name: &str,
        is_top: bool,
        include_p: bool,
        extra_boundary_term: Option<PauliGrade>,
    ) -> BoundaryPatchSpec {
        let nx = 4;
        let w = 3;
        let mut active_terms: Vec<ActivePatchTerm> = catalog
            .families
            .iter()
            .filter(|f| include_p || f.family != "P_i")
            .map(|f| ActivePatchTerm {
                family: f.family.clone(),
                templates_by_region: f.templates_by_region.clone(),
                y_domain: f.y_domain,
            })
            .collect();

        if let Some(extra) = extra_boundary_term {
            active_terms.push(ActivePatchTerm {
                family: SmolStr::new("extra"),
                templates_by_region: BTreeMap::from([(RegionClassId(1), extra)]),
                y_domain: YDomain::SingleRow { at_top: false },
            });
        }

        // Bulk anchor at (0, 1): A_{(0,1)} -> e, B_{(0,1)} -> m
        let shift_to_y1 = |g: &PauliGrade| -> PauliGrade {
            PauliGrade {
                factors: g
                    .factors
                    .iter()
                    .map(|((off, s), &ax)| {
                        ((CellOffset::new(off.0[0], off.0[1] + 1), s.clone()), ax)
                    })
                    .collect(),
            }
        };
        let a_anchor = shift_to_y1(&catalog.families[0].templates_by_region[&RegionClassId(0)]);
        let b_anchor = shift_to_y1(&catalog.families[1].templates_by_region[&RegionClassId(0)]);
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();

        let excluded_opposite_sites = if is_top {
            // Checking top (y=W): exclude bottom rough edges d_i and h_{i,0}
            (0..nx)
                .flat_map(|x| vec![(x, 0, SmolStr::new("d")), (x, 0, SmolStr::new("h"))])
                .collect()
        } else {
            // Checking bottom (y=0): exclude top smooth edges h_{i,W}
            (0..nx).map(|x| (x, w, SmolStr::new("h"))).collect()
        };

        BoundaryPatchSpec {
            boundary_name: SmolStr::new(boundary_name),
            is_top,
            n_cells_x: nx,
            height_w: w,
            bottom_region: RegionClassId(1),
            top_region: RegionClassId(2),
            bulk_region: RegionClassId(0),
            active_terms,
            anchor_stabilizers: vec![(a_anchor, e), (b_anchor, m)],
            excluded_opposite_sites,
        }
    }

    #[test]
    fn syndrome_matches_toric_boundary_paper_derivations() {
        let (theory, catalog) = z2_toric_catalog_and_theory();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();

        // P_i = Z_{d_0} Z_{h_0} Z_{d_1} has trivial syndrome 1
        let p_grade = catalog.families[2].templates_by_region[&RegionClassId(1)].clone();
        let p_charge = synth_syndrome(
            &catalog,
            &theory,
            &GradeSet::Single(p_grade.clone()),
            RegionClassId(1),
        )
        .unwrap();
        assert!(p_charge.is_trivial());

        // X_{d_i} excites P_(-1,0) and P_(0,0) with m, net charge 1
        let xd = PauliGrade::single(CellOffset::new(0, 0), "d", PauliAxis::X);
        let xd_charge = synth_syndrome(
            &catalog,
            &theory,
            &GradeSet::Single(xd.clone()),
            RegionClassId(1),
        )
        .unwrap();
        assert_eq!(xd_charge.net_charges(&theory).as_slice(), &[AnyonId(0)]);
        let ChargeSet::Single(xd_c) = &xd_charge else {
            unreachable!()
        };
        assert_eq!(xd_c.terms.len(), 2);
        assert!(xd_c.terms.iter().all(|(_, id)| *id == m));

        // Z_{d_i} excites ONLY A_(0,0) with e, net charge e
        let zd = PauliGrade::single(CellOffset::new(0, 0), "d", PauliAxis::Z);
        let zd_charge =
            synth_syndrome(&catalog, &theory, &GradeSet::Single(zd), RegionClassId(1)).unwrap();
        assert_eq!(zd_charge.net_charges(&theory).as_slice(), &[e]);

        // Z_{h_i} excites A_(0,0) and A_(1,0) with e, net charge 1
        let zh = PauliGrade::single(CellOffset::new(0, 0), "h", PauliAxis::Z);
        let zh_charge =
            synth_syndrome(&catalog, &theory, &GradeSet::Single(zh), RegionClassId(1)).unwrap();
        assert_eq!(zh_charge.net_charges(&theory).as_slice(), &[AnyonId(0)]);

        // T-Braid: [P_i, X_{d_i}]_+ = 0 matches M(e, m)^1 = -1; inconsistent annotation triggers E0340
        assert!(
            check_braid_consistency(
                &theory,
                &p_grade,
                &StringAnnotation {
                    anyon: e,
                    crossing_number: 1
                },
                &xd,
                &StringAnnotation {
                    anyon: m,
                    crossing_number: 1
                },
                Span::dummy(),
            )
            .is_ok()
        );
        let bad_braid = check_braid_consistency(
            &theory,
            &p_grade,
            &StringAnnotation {
                anyon: e,
                crossing_number: 1,
            },
            &xd,
            &StringAnnotation {
                anyon: e,
                crossing_number: 1,
            },
            Span::dummy(),
        )
        .unwrap_err();
        assert_eq!(bad_braid.code, DiagCode::E0340);
    }

    #[test]
    fn real_t_bdy_derives_rough_and_smooth_and_rejects_gapless_or_mismatch() {
        let (theory, catalog) = z2_toric_catalog_and_theory();
        let one = theory.inner().anyon_by_name("1").unwrap();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();
        let f = theory.inner().anyon_by_name("f").unwrap();

        let sub_1e = AnyonSubgroup::new(vec![one, e]);
        let sub_1m = AnyonSubgroup::new(vec![one, m]);
        let sub_1f = AnyonSubgroup::new(vec![one, f]);

        // Rough bottom (y = 0) with P_i derives {1, e}
        let rough_patch = build_patch_from_catalog(&theory, &catalog, "∂Λ", false, true, None);
        let derived_rough = check_patch(&theory, &rough_patch, &sub_1e)
            .expect("rough boundary should condense {1, e}");
        assert_eq!(derived_rough, sub_1e);

        // Claiming {1, m} on rough boundary triggers E0311
        let mismatch = check_patch(&theory, &rough_patch, &sub_1m).unwrap_err();
        assert_eq!(mismatch[0].code, DiagCode::E0311);

        // Claiming {1, f} triggers E0360
        let non_lag = check_patch(&theory, &rough_patch, &sub_1f).unwrap_err();
        assert_eq!(non_lag[0].code, DiagCode::E0360);

        // Smooth top (y = W) derives {1, m}
        let smooth_patch = build_patch_from_catalog(&theory, &catalog, "∂top", true, true, None);
        let derived_smooth = check_patch(&theory, &smooth_patch, &sub_1m)
            .expect("smooth top should condense {1, m}");
        assert_eq!(derived_smooth, sub_1m);

        // Claiming {1, e} on smooth top triggers E0311
        let top_mismatch = check_patch(&theory, &smooth_patch, &sub_1e).unwrap_err();
        assert_eq!(top_mismatch[0].code, DiagCode::E0311);

        // Gapless boundary (missing P_i at y=0) derives {1, e, m, f} and fails E0360
        let gapless_patch = build_patch_from_catalog(&theory, &catalog, "∂Λ", false, false, None);
        let gapless_err = check_patch(&theory, &gapless_patch, &sub_1e).unwrap_err();
        assert_eq!(gapless_err[0].code, DiagCode::E0360);

        // Strong x -> ∞ limit (X_{d_i} instead of P_i at y=0) derives {1, m} automatically!
        let xd = PauliGrade::single(CellOffset::new(0, 0), "d", PauliAxis::X);
        let strong_x_patch =
            build_patch_from_catalog(&theory, &catalog, "∂Λ", false, false, Some(xd));
        let derived_strong_x = check_patch(&theory, &strong_x_patch, &sub_1m)
            .expect("strong-x boundary should condense {1, m}");
        assert_eq!(derived_strong_x, sub_1m);
    }

    #[test]
    fn boundary_patch_rejects_undersized_and_boundary_crossing_geometry() {
        let (theory, catalog) = z2_toric_catalog_and_theory();
        let one = theory.inner().anyon_by_name("1").unwrap();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let sub_1e = AnyonSubgroup::new(vec![one, e]);

        // Circumference 2 with supports spanning 1 cell: offsets would wrap onto each other.
        let mut narrow = build_patch_from_catalog(&theory, &catalog, "∂Λ", false, true, None);
        narrow.n_cells_x = 2;
        let err = check_patch(&theory, &narrow, &sub_1e).unwrap_err();
        assert_eq!(err[0].code, DiagCode::E0201);

        // Height 2 leaves no bulk row between the boundaries.
        let mut short = build_patch_from_catalog(&theory, &catalog, "∂Λ", false, true, None);
        short.height_w = 2;
        let err = check_patch(&theory, &short, &sub_1e).unwrap_err();
        assert_eq!(err[0].code, DiagCode::E0201);

        // A star family without boundary templates reaches below y = 0: rejected, not truncated.
        let mut crossing = build_patch_from_catalog(&theory, &catalog, "∂Λ", false, true, None);
        crossing.active_terms[0]
            .templates_by_region
            .remove(&RegionClassId(1));
        let err = check_patch(&theory, &crossing, &sub_1e).unwrap_err();
        assert_eq!(err[0].code, DiagCode::E0201);
    }

    #[test]
    fn boundary_charge_absorption_and_conserves_work_across_stages() {
        let (theory, mut catalog) = z2_toric_catalog_and_theory();
        let one = theory.inner().anyon_by_name("1").unwrap();
        let e = theory.inner().anyon_by_name("e").unwrap();
        let m = theory.inner().anyon_by_name("m").unwrap();
        catalog
            .condensed_boundaries
            .insert(RegionClassId(1), AnyonSubgroup::new(vec![one, e]));

        let make_op = |grade: PauliGrade, reg: RegionClassId| -> OpTy {
            let charge =
                synth_syndrome(&catalog, &theory, &GradeSet::Single(grade.clone()), reg).unwrap();
            OpTy {
                alg: AlgId(0),
                herm: Herm::Herm,
                supp: SuppTemplate {
                    region: reg,
                    sites: Default::default(),
                },
                reps: crate::reps::Reps {
                    pauli: GradeSet::Single(grade),
                    factors: crate::reps::AlgFactors::PAULI,
                    parity: crate::reps::ParitySet::Even,
                    anyon: charge,
                    spacetime: StrictIndices::default(),
                },
                frame: crate::ty::OpFrame::Bare,
            }
        };

        let op_zd_bdy = make_op(
            PauliGrade::single(CellOffset::new(0, 0), "d", PauliAxis::Z),
            RegionClassId(1),
        );
        assert!(
            check_boundary_charge_absorption(&catalog, &theory, "Z_d", &op_zd_bdy, Span::dummy())
                .is_ok()
        );

        // Uncompensated net charge `e` in bulk (RegionClassId(0)) is rejected with E0311
        let op_single_e_bulk = OpTy {
            alg: AlgId(0),
            herm: Herm::Herm,
            supp: SuppTemplate::single(RegionClassId(0), CellOffset::new(0, 0), "u"),
            reps: crate::reps::Reps {
                pauli: GradeSet::identity(),
                factors: crate::reps::AlgFactors::PAULI,
                parity: crate::reps::ParitySet::Even,
                anyon: ChargeSet::Single(AnyonCharge::single("A_v@(0,1)", e)),
                spacetime: StrictIndices::default(),
            },
            frame: crate::ty::OpFrame::Bare,
        };
        let bulk_err = check_boundary_charge_absorption(
            &catalog,
            &theory,
            "E_bulk",
            &op_single_e_bulk,
            Span::dummy(),
        )
        .unwrap_err();
        assert_eq!(bulk_err.code, DiagCode::E0311);

        // Uncompensated `m` on rough boundary {1, e} is rejected with E0311
        let op_single_m = OpTy {
            alg: AlgId(0),
            herm: Herm::Herm,
            supp: SuppTemplate::single(RegionClassId(1), CellOffset::new(0, 0), "h"),
            reps: crate::reps::Reps {
                pauli: GradeSet::identity(),
                factors: crate::reps::AlgFactors::PAULI,
                parity: crate::reps::ParitySet::Even,
                anyon: ChargeSet::Single(AnyonCharge::single("B_p@(0,0)", m)),
                spacetime: StrictIndices::default(),
            },
            frame: crate::ty::OpFrame::Bare,
        };
        let bdy_m_err = check_boundary_charge_absorption(
            &catalog,
            &theory,
            "M_bdy",
            &op_single_m,
            Span::dummy(),
        )
        .unwrap_err();
        assert_eq!(bdy_m_err.code, DiagCode::E0311);

        // Cons(H): Stage A (with X_{d_i}) preserves A_v and B_p; Stage B (with Z_{d_i}) drops A_v at y=0 -> E0320
        let op_xd = make_op(
            PauliGrade::single(CellOffset::new(0, 0), "d", PauliAxis::X),
            RegionClassId(1),
        );
        let stage_a_terms = [TermCheckEntry {
            name: "X_d",
            op: &op_xd,
            valid_regions: &[RegionClassId(1)],
        }];
        assert!(
            check_conserves(
                &catalog,
                &theory,
                &stage_a_terms,
                &[SmolStr::new("A_v"), SmolStr::new("B_p")],
                Span::dummy()
            )
            .is_ok()
        );

        let stage_b_terms = [
            TermCheckEntry {
                name: "X_d",
                op: &op_xd,
                valid_regions: &[RegionClassId(1)],
            },
            TermCheckEntry {
                name: "Z_d",
                op: &op_zd_bdy,
                valid_regions: &[RegionClassId(1)],
            },
        ];
        let cons_b = compute_conserved(&catalog, &theory, &stage_b_terms);
        assert!(matches!(
            cons_b.get("A_v").unwrap().mask,
            ConservedLayerMask::InteriorOnly { .. }
        ));
        assert!(cons_b.get("B_p").unwrap().conserved_all_layers);

        let e0320 = check_conserves(
            &catalog,
            &theory,
            &stage_b_terms,
            &[SmolStr::new("A_v")],
            Span::dummy(),
        )
        .unwrap_err();
        assert_eq!(e0320[0].code, DiagCode::E0320);

        // A bulk perturbation Z_h acts on every bulk row, so it must break A_v on all of
        // them, not only on the representative row of the bulk class.
        let op_zh_bulk = make_op(
            PauliGrade::single(CellOffset::new(0, 0), "h", PauliAxis::Z),
            RegionClassId(0),
        );
        let bulk_terms = [TermCheckEntry {
            name: "Z_h",
            op: &op_zh_bulk,
            valid_regions: &[RegionClassId(0)],
        }];
        let cons_bulk = compute_conserved(&catalog, &theory, &bulk_terms);
        let ConservedLayerMask::InteriorOnly {
            conserved_y,
            unconserved_y,
        } = &cons_bulk.get("A_v").unwrap().mask
        else {
            panic!("A_v should be partially broken");
        };
        assert_eq!(unconserved_y, &vec![1, 2]);
        assert_eq!(conserved_y, &vec![0, 3]);

        // Sanity check: AbelianDouble::from_group works for Z_3 too
        let d_z3 = AbelianTopoTheory::new(AbelianDouble::from_group(FinGroup::cyclic(3)));
        assert_eq!(d_z3.anyons().len(), 9);
    }
}
