//! Structure expansion and global rules of the type checker: strip geometry, the anyon-labelled stabilizer catalog, syndrome synthesis
//! for `T-Gen`, `T-Bdy` at the declared parameter point, `T-Ham` charge absorption,
//! automatic `T-Braid` cross-checks and `Cons(H)`.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use weyl_canonical::PauliAxis;
use weyl_group::{AnyonId, AnyonSubgroup, AnyonTheory};
use weyl_syntax::{ClaimCause, ClaimFailure, DiagCode, Diagnostic, Span};
use weyl_types::{
    ActivePatchTerm, AlgId, AnyonCharge, BoundaryPatchSpec, CellOffset, ChargeSet,
    ChargeTheory as _, ConservedLayerMask, ConservedSet, GradeSet, Herm, Kind, OpTy, PauliGrade,
    RegionClassId, SiteRef, StabilizerCatalog, StabilizerFamilySpec, StrictIndices, SuppTemplate,
    SyndromeCharges, YDomain, check_boundary_charge_absorption, check_syndrome_braiding,
    diagnose_conserves, synth_syndrome, synth_syndrome_at_row, verify_boundary_condensation,
};

use super::Elaborator;
use crate::hir::{
    CompIdx, CondensationPlace, ConservedSummary, DefineDecl, DomainExpr, Expr, ExprId,
    FamilyTemplates, GivenIdentity, Item, PointValue, ScalarExpr,
};
use crate::lattice::{BOTTOM, BULK, Lattice, TOP};
use crate::query::{self, grade_elems};
use weyl_types::bdy::extents;

/// Per-region templates of an indexed operator family (`A_v`, `B_p`, `P_i`).
pub(super) type FamilyDef = FamilyTemplates;

#[derive(Debug, Clone)]
pub(super) struct DeferredCondense {
    pub boundary: SmolStr,
    pub anyons: Vec<SmolStr>,
    pub place: Option<CondensationPlace>,
    pub span: Span,
}

/// Value of a coefficient at a declared parameter point.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CoeffAt {
    Zero,
    NonZero,
    /// Depends on a parameter the point does not fix.
    Unknown(SmolStr),
}

impl CoeffAt {
    fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, _) | (_, Self::Zero) => Self::Zero,
            (Self::Unknown(n), _) | (_, Self::Unknown(n)) => Self::Unknown(n),
            (Self::NonZero, Self::NonZero) => Self::NonZero,
        }
    }
}

impl Elaborator {
    // =========================================================================
    // Stage 2: structure expansion
    // =========================================================================

    /// Fix the anyon theory from `given 𝒞 : topological order D(G)`.
    pub(super) fn init_topological_order(&mut self) {
        let declared: Vec<(crate::hir::ItemId, SmolStr)> = self
            .module
            .items
            .iter()
            .filter_map(|(id, item)| match item {
                Item::Given(decl) => match &decl.identity {
                    crate::hir::GivenIdentity::TopoOrder { group, .. } => {
                        Some((id, GivenIdentity::topo_group_name(group)))
                    }
                    _ => None,
                },
                _ => None,
            })
            .collect();
        for (id, group) in declared {
            if let Some(theory) =
                <weyl_types::AbelianTopoTheory as weyl_types::TopoTheory>::from_declaration(&group)
            {
                self.topo = theory;
            } else {
                let span = self
                    .module
                    .spans
                    .items
                    .get(&id)
                    .copied()
                    .unwrap_or(Span::dummy());
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        "unknown topological order: expected the quantum double `D(G)` of a finite abelian group",
                    )
                    .with_primary_label(span, "not a theory the type checker can compute with")
                    .with_help("write e.g. `topological order D(ℤ₂)` or `D(ℤ₂ × ℤ₂)`"),
                );
            }
        }
    }

    pub(super) fn init_geometry(&mut self) {
        self.geom = Lattice::from_items(self.module.items.iter().map(|(_, item)| item));
        if !self.geom.open_y() {
            for end in [self.geom.bottom.clone(), self.geom.top.clone()]
                .into_iter()
                .flatten()
            {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0201,
                        format!(
                            "boundary `{}` is declared on a lattice with no open end",
                            end.name
                        ),
                    )
                    .with_primary_label(Span::dummy(), "a torus has no boundary rows"),
                );
            }
        }
        self.module.lattice = self.geom.clone();
    }

    /// Record the per-region templates of an indexed family definition.
    pub(super) fn register_family(&mut self, decl: &DefineDecl, body: ExprId) {
        let (Some(idx), Some(domain)) = (&decl.index_param, &decl.domain) else {
            return;
        };
        let Some(op) = super::get_op_ty(&self.module, body) else {
            return;
        };
        let GradeSet::Single(grade) = &op.reps.pauli else {
            return;
        };

        let product_axis = |body: ExprId| match &self.module.exprs[body] {
            Expr::Gen {
                comp: CompIdx::Pauli(ax),
                generator,
                ..
            } => Some((*ax, generator.clone())),
            _ => None,
        };
        // The lattice templates name edges only; a field other than the primary qubit
        // field qualifies them, as it does its generators' grades.
        let qualified = |this: &Self,
                         (templates, rows): (BTreeMap<RegionClassId, PauliGrade>, YDomain),
                         generator: &str| {
            let templates = templates
                .into_iter()
                .map(|(region, grade)| {
                    let factors = grade
                        .factors
                        .into_iter()
                        .map(|((offset, label), axis)| {
                            let label = this.qubit_site_label(generator, &label).unwrap_or(label);
                            ((offset, label), axis)
                        })
                        .collect();
                    (region, PauliGrade { factors })
                })
                .collect::<BTreeMap<_, _>>();
            (templates, rows)
        };
        // A family carries one template per cell, so a cell with several vertex (or
        // plaquette) sublattices, like the honeycomb's A and B, would keep only the first.
        let sublattices: Option<Vec<&str>> = match &self.module.exprs[body] {
            Expr::Prod {
                domain: DomainExpr::IncidentEdges { .. },
                ..
            } => Some(
                self.geom
                    .unit_cell
                    .stars
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect(),
            ),
            Expr::Prod {
                domain: DomainExpr::BoundaryEdges { .. },
                ..
            } => Some(
                self.geom
                    .unit_cell
                    .plaquettes
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect(),
            ),
            _ => None,
        };
        if sublattices.is_some() && self.geom.unit_cell.kind.vectors.len() > 2 {
            let span = self
                .define_spans
                .get(&decl.name)
                .copied()
                .unwrap_or(Span::dummy());
            self.diagnostics.push(
                weyl_syntax::ClaimFailure::Undecided(weyl_syntax::ClaimCause::Unsupported)
                    .diagnostic("edge templates require at most two independent translations")
                    .with_primary_label(span, "the third displacement cannot be represented")
                    .with_help("write the interaction on an explicit finite patch"),
            );
            return;
        }
        if let Some(names) = sublattices
            && names.len() > 1
        {
            let span = self
                .define_spans
                .get(&decl.name)
                .copied()
                .unwrap_or(Span::dummy());
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0201,
                    format!(
                        "`{}` ranges over {} inequivalent sublattices ({}) of `{}`, but an indexed family has one template per unit cell",
                        decl.name,
                        names.len(),
                        names.join(", "),
                        self.geom.name,
                    ),
                )
                .with_primary_label(span, "only one sublattice would be kept"),
            );
            return;
        }
        let geometric = match &self.module.exprs[body] {
            Expr::Prod {
                domain: DomainExpr::IncidentEdges { .. },
                body: inner,
                ..
            } => product_axis(*inner)
                .map(|(ax, g)| qualified(self, (self.geom.star(ax), YDomain::VertexRows), &g)),
            Expr::Prod {
                domain: DomainExpr::BoundaryEdges { .. },
                body: inner,
                ..
            } => product_axis(*inner).map(|(ax, g)| {
                qualified(self, (self.geom.plaquette(ax), YDomain::PlaquetteRows), &g)
            }),
            _ => None,
        };
        let (templates, y_domain) = match geometric {
            Some(found) => found,
            None => match domain {
                DomainExpr::Cells(boundary) => match self.geom.region_of(boundary) {
                    Some(region) => (
                        BTreeMap::from([(region, grade.clone())]),
                        YDomain::SingleRow {
                            at_top: region == TOP,
                        },
                    ),
                    None => return,
                },
                DomainExpr::Plaquettes(_) => (
                    BTreeMap::from([(BULK, grade.clone())]),
                    YDomain::PlaquetteRows,
                ),
                _ => (BTreeMap::from([(BULK, grade.clone())]), YDomain::VertexRows),
            },
        };

        let def = FamilyDef {
            base: decl.name.clone(),
            name: SmolStr::new(format!("{}_{idx}", decl.name)),
            templates,
            y_domain,
        };
        // Stage 3: every placement of the family must stay inside the open ends.
        let w = self.geom.ref_height(self.r_max);
        let rows = if self.geom.open_y() {
            def.y_domain.y_rows(w)
        } else {
            Vec::new()
        };
        for y in rows {
            let region = self.geom.region_of_row(y, w, self.r_max);
            let tmpl = def.templates.get(&region).or_else(|| match def.y_domain {
                YDomain::VertexRows | YDomain::PlaquetteRows => def.templates.get(&BULK),
                YDomain::SingleRow { .. } | YDomain::ExplicitY(_) => def.templates.values().next(),
            });
            if let Some(t) = tmpl
                && let Err(e) = self.geom.check_placement(t, y, w)
            {
                let span = self
                    .define_spans
                    .get(&decl.name)
                    .copied()
                    .unwrap_or(Span::dummy());
                self.diagnostics.push(
                    Diagnostic::error(DiagCode::E0201, format!("{e} in `{}`", def.name))
                        .with_primary_label(span, "index leaves the lattice")
                        .with_help("restrict the definition to rows where all of its sites exist"),
                );
                return;
            }
        }

        match self.module.families.iter_mut().find(|f| f.base == def.base) {
            Some(slot) => *slot = def,
            None => self.module.families.push(def),
        }
    }

    fn family_by_name(&self, name: &str) -> Option<&FamilyDef> {
        query::family(&self.module, name)
    }

    /// Build the anyon-labelled stabilizer catalog from `with α ↔ S = −1 or …` clauses.
    pub(super) fn rebuild_catalog(&mut self) {
        let mut labelled: Vec<(SmolStr, SmolStr, Span)> = Vec::new();
        for (id, item) in self.module.items.iter() {
            let Item::Given(decl) = item else { continue };
            let GivenIdentity::TopoOrder { excitations, .. } = &decl.identity else {
                continue;
            };
            let span = self
                .module
                .spans
                .items
                .get(&id)
                .copied()
                .unwrap_or(Span::dummy());
            for excitation in excitations {
                for detector in &excitation.detectors {
                    labelled.push((excitation.anyon.clone(), detector.family.clone(), span));
                }
            }
        }

        let mut catalog = StabilizerCatalog::default();
        for (anyon, fam_name, span) in labelled {
            let Some(excitation) = self.topo.inner().anyon_by_name(&anyon) else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0360,
                        format!("unknown anyon `{anyon}` in the excitation map"),
                    )
                    .with_primary_label(span, "unknown anyon label"),
                );
                continue;
            };
            let Some(fam) = self.family_by_name(&fam_name) else {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "`{anyon} ↔ {fam_name} = −1` refers to `{fam_name}`, which is not a defined stabilizer family"
                        ),
                    )
                    .with_primary_label(span, "unknown stabilizer family"),
                );
                continue;
            };
            catalog.families.push(StabilizerFamilySpec {
                family: fam.name.clone(),
                templates_by_region: fam.templates.clone(),
                y_domain: fam.y_domain,
                excitation,
                dual_probe: None,
            });
        }

        // Region classes for the support radius of the registered stabilizers (stage 2).
        let (dx, dy) = extents(
            catalog
                .families
                .iter()
                .flat_map(|f| f.templates_by_region.values()),
        );
        self.r_max = self.r_max.max(dx).max(dy).max(1);
        self.apply_region_classes(&mut catalog);

        // A stabilizer is a closed string of the anyon that its own single-site factors create,
        // which is the anyon it winds around the excitation it detects (used by `T-Braid`).
        let mut probes: Vec<Option<AnyonId>> = Vec::with_capacity(catalog.families.len());
        for fam in &catalog.families {
            let mut created: Vec<AnyonId> = Vec::new();
            let mut undetermined = false;
            for (region, tmpl) in &fam.templates_by_region {
                for ((off, sub), &ax) in &tmpl.factors {
                    let single = GradeSet::Single(PauliGrade::single(*off, sub.clone(), ax));
                    let charge = match synth_syndrome(&catalog, &self.topo, &single, *region) {
                        Ok(ChargeSet::Single(charge)) => charge,
                        Ok(ChargeSet::Mixed(_)) => continue,
                        // No single created anyon: the probe is unknown.
                        Err(_) => {
                            undetermined = true;
                            continue;
                        }
                    };
                    for (_, id) in &charge.terms {
                        if !created.contains(id) {
                            created.push(*id);
                        }
                    }
                }
            }
            probes.push(if created.len() == 1 && !undetermined {
                Some(created[0])
            } else {
                None
            });
        }
        for (fam, probe) in catalog.families.iter_mut().zip(probes) {
            fam.dual_probe = probe;
        }

        self.catalog = catalog;
    }

    /// Lay out the reference strip and its region classes for the current `r_max`.
    fn apply_region_classes(&self, catalog: &mut StabilizerCatalog) {
        let r = self.r_max.max(1);
        catalog.ref_height_w = self.geom.ref_height(r);
        catalog.region_rep_y = self
            .geom
            .region_classes(r)
            .into_iter()
            .map(|(class, rep)| (class.id, rep))
            .collect();
        if self.geom.open_y() {
            catalog.bottom_region = Some(BOTTOM);
            catalog.top_region = Some(TOP);
        } else {
            catalog.bottom_region = None;
            catalog.top_region = None;
        }
    }

    fn bulk_row(&self) -> i32 {
        self.catalog.region_rep_y.get(&BULK).copied().unwrap_or(1)
    }

    /// Every Hamiltonian under check, and both sides of every `expand … around …`, must
    /// decompose into additive terms within the term budget (`E0301`). Later rules and
    /// lowering skip one that does not: it is reported here, once, at its definition.
    fn check_decomposable(&mut self, targets: &[SmolStr]) {
        let mut names: Vec<SmolStr> = targets.to_vec();
        for (_, item) in self.module.items.iter() {
            let Item::Expand(decl) = item else { continue };
            for side in [decl.target, decl.around] {
                if let Expr::Ref { name, .. } = &self.module.exprs[side] {
                    names.push(name.clone());
                }
            }
        }
        let mut seen = rustc_hash::FxHashSet::default();
        for name in names {
            if !seen.insert(name.clone()) {
                continue;
            }
            let Err(why) = query::ham_terms(&self.module, &name) else {
                continue;
            };
            let span = self
                .module
                .items
                .iter()
                .filter(|(_, item)| matches!(item, Item::Define(d) if d.name == name))
                .filter_map(|(id, _)| self.module.spans.items.get(&id).copied())
                .last()
                .unwrap_or(Span::dummy());
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0301,
                    format!("`{name}` cannot be decomposed into additive terms: {why}"),
                )
                .with_primary_label(span, "too many terms to check")
                .with_help(
                    "write the operator with fewer distinct terms, or as a sum `Σ` over a domain",
                ),
            );
        }
    }

    /// Grow the support radius to cover every term of the Hamiltonians under check, so that
    /// rows closer than `R_max` to an open end are their own region classes. An operator
    /// that cannot be decomposed is reported by [`Self::check_decomposable`].
    fn settle_support_radius(&mut self, targets: &[SmolStr], span: Span) {
        let mut r = self.r_max;
        for target in targets {
            let terms = query::ham_terms(&self.module, target).unwrap_or_default();
            for term in terms {
                if let Some(op) = super::get_op_ty(&self.module, term.body) {
                    let (dx, dy) = extents(grade_elems(&op.reps.pauli).into_iter());
                    r = r.max(dx).max(dy);
                }
            }
        }
        if r != self.r_max {
            self.r_max = r;
            let mut catalog = std::mem::take(&mut self.catalog);
            self.apply_region_classes(&mut catalog);
            self.catalog = catalog;
        }
        if let Err(e) = self.geom.check_self_overlap(self.r_max) {
            self.diagnostics.push(
                Diagnostic::error(DiagCode::E0201, e.to_string())
                    .with_primary_label(span, "lattice too small for the support radius")
                    .with_help(format!(
                        "use a periodic size of at least {}",
                        2 * i64::from(self.r_max) + 1
                    )),
            );
        }
    }

    /// Region class a generator sits in: the enclosing binder's class if it is fixed, else the
    /// boundary that owns its sublattice, else the bulk.
    pub(super) fn gen_region(&self, label: &str) -> RegionClassId {
        self.region_ctx
            .iter()
            .rev()
            .find_map(|r| *r)
            .or_else(|| self.geom.region_of_label(label))
            .unwrap_or(BULK)
    }

    /// `T-Gen` charge: the local syndrome of the generator against the catalog.
    ///
    /// A single generator always has a single-branch charge. If the charge is not a single
    /// anyon (non-unique fusion at a stabilizer), an `E0370` error is reported and the trivial
    /// charge is returned so elaboration can continue; the module does not check.
    pub(super) fn gen_charge(
        &mut self,
        axis: PauliAxis,
        offset: CellOffset,
        label: &SmolStr,
        region: RegionClassId,
        span: Span,
    ) -> AnyonCharge {
        let charges = SyndromeCharges {
            catalog: &self.catalog,
            theory: &self.topo,
        };
        let site = SiteRef {
            offset,
            label: label.clone(),
            region,
        };
        match charges.of_generator(axis, &site) {
            Ok(charge) => charge,
            Err(e) => {
                let msg = format!("the charge of this generator is not a single anyon: {e}");
                if !self.diagnostics.iter().any(|d| d.message == msg) {
                    self.diagnostics.push(
                        Diagnostic::error(DiagCode::E0370, msg)
                            .with_primary_label(span, "non-unique fusion"),
                    );
                }
                AnyonCharge::trivial()
            }
        }
    }

    // =========================================================================
    // Hamiltonian term decomposition
    // =========================================================================

    fn unresolved_site(&mut self, msg: String, span: Span) {
        if self.diagnostics.iter().any(|d| d.message == msg) {
            return;
        }
        self.diagnostics.push(
            Diagnostic::error(DiagCode::E0201, msg)
                .with_primary_label(span, "cannot place this term on the lattice")
                .with_help("index sites by sublattice and cell, e.g. `σᶻ_{h_i}`"),
        );
    }

    // =========================================================================
    // Stage 6: global rules
    // =========================================================================

    pub(super) fn run_global_rules(&mut self) {
        self.module.hamiltonian = self.hamiltonian.clone();
        self.recheck_equilibrium_selections();
        let mut targets: Vec<SmolStr> =
            query::model_hamiltonian(&self.module).into_iter().collect();
        targets.extend(self.deferred_ham.iter().map(|(t, _)| t.clone()));
        targets.extend(self.deferred_conserves.iter().map(|(t, _, _)| t.clone()));
        let span = self
            .deferred_ham
            .first()
            .map(|(_, s)| *s)
            .unwrap_or(Span::dummy());
        self.check_decomposable(&targets);
        if !self.catalog.families.is_empty() {
            self.settle_support_radius(&targets, span);
        }

        for claim in std::mem::take(&mut self.deferred_condenses) {
            self.check_condenses(&claim);
        }
        for (target, span) in std::mem::take(&mut self.deferred_ham) {
            self.check_ham_charges(&target, span);
        }

        // Cons(H) for every Hamiltonian that a claim or an expansion refers to.
        let mut wanted: Vec<(SmolStr, Span)> = Vec::new();
        let conserves = std::mem::take(&mut self.deferred_conserves);
        for (target, _, span) in &conserves {
            wanted.push((target.clone(), *span));
        }
        let mut sectors = Vec::new();
        for (id, item) in self.module.items.iter() {
            let Item::Expand(decl) = item else { continue };
            let Expr::Ref { name, .. } = &self.module.exprs[decl.target] else {
                continue;
            };
            let span = self
                .module
                .spans
                .items
                .get(&id)
                .copied()
                .unwrap_or(Span::dummy());
            wanted.push((name.clone(), span));
            if let Some(crate::hir::ExpansionSector::ConservedPlus(sector)) = &decl.sector {
                sectors.push((name.clone(), sector.clone(), span));
            }
        }
        if let Some(h) = self.hamiltonian.clone() {
            wanted.push((h, Span::dummy()));
        }

        let mut computed: FxHashMap<SmolStr, ConservedSet> = FxHashMap::default();
        for (target, span) in wanted {
            if computed.contains_key(&target) || self.module.families.is_empty() {
                continue;
            }
            let cons = self.conserved_of(&target, span);
            for entry in &cons.entries {
                let rows = query::family(&self.module, &entry.family)
                    .map(|f| f.y_domain.y_rows(self.catalog.ref_height_w))
                    .unwrap_or_default();
                let (conserved_rows, unconserved) = match &entry.mask {
                    ConservedLayerMask::All => (rows, Vec::new()),
                    ConservedLayerMask::None => (Vec::new(), rows),
                    ConservedLayerMask::InteriorOnly {
                        conserved_y,
                        unconserved_y,
                    } => (conserved_y.clone(), unconserved_y.clone()),
                };
                // A row is broken only where a term demonstrably breaks it; the rest of
                // the rows not shown conserved are undecided.
                let (broken_rows, undecided_rows) = unconserved
                    .into_iter()
                    .partition(|y| entry.broken_by.iter().any(|(row, _)| row == y));
                self.module.conserved.push(ConservedSummary {
                    hamiltonian: target.clone(),
                    family: entry.family.clone(),
                    conserved_rows,
                    broken_rows,
                    undecided_rows,
                    broken_by: entry.broken_by.clone(),
                    undecided_by: entry.undecided_by.clone(),
                });
            }
            computed.insert(target, cons);
        }

        self.check_operator_equations();

        // `claim H conserves S₁, S₂, …` (E0320).
        for (target, mut declared, span) in conserves {
            // A quadratic momentum-space operator `Σ h_ab(k) c†_{ka} c_{kb}` commutes with
            // `N` by construction, and with `Sᶻ` exactly when no entry connects labels of
            // different `Sᶻ`.
            if let Some(bands) = self.module.band_structures.get(&target) {
                let mut broken = Vec::new();
                use weyl_types::prelude::BandCharge;
                declared.retain(|q| match self.module.symbols.band_charge(q) {
                    Some(BandCharge::ParticleNumber) => false,
                    Some(BandCharge::SpinZ) => {
                        if !bands.conserves_spin_z() {
                            broken.push(q.clone());
                        }
                        false
                    }
                    None => true,
                });
                for q in broken {
                    self.diagnostics.push(
                        ClaimFailure::Refuted(DiagCode::E0320).diagnostic(
                            format!("{target} does not conserve {q}"),
                        )
                        .with_primary_label(span, format!("[{q}, {target}] ≠ 0"))
                        .with_reasoning(
                            "T-Cons",
                            Some(span),
                            format!(
                                "the one-particle matrix of {target} couples labels of different {q}, or its labels are not spin-½ states"
                            ),
                        ),
                    );
                }
                if declared.is_empty() {
                    continue;
                }
            }
            match computed.get(&target) {
                Some(cons) => {
                    if let Err(diags) = diagnose_conserves(cons, &declared, span) {
                        self.diagnostics.extend(diags);
                    }
                }
                None => self.diagnostics.push(
                    ClaimFailure::Undecided(ClaimCause::MissingInput)
                        .diagnostic(format!(
                            "cannot compute Cons({target}): no stabilizers are labelled with anyons"
                        ))
                        .with_primary_label(span, "no registered stabilizers")
                        .with_help("declare the excitation map, e.g. `with e ↔ A_v = −1`"),
                ),
            }
        }

        // `in the sector where every conserved S₁, S₂ equals +1` must name known stabilizers;
        // which of their rows are constrained follows Cons(H) automatically.
        for (target, sector, span) in sectors {
            for name in sector {
                let known = computed
                    .get(&target)
                    .is_some_and(|c| c.entries.iter().any(|e| e.family == name))
                    || self.family_by_name(&name).is_some();
                if !known {
                    self.diagnostics.push(
                        Diagnostic::error(
                            DiagCode::E0320,
                            format!("sector refers to conserved `{name}`, which is not a defined stabilizer family"),
                        )
                        .with_primary_label(span, format!("unknown conserved charge `{name}`")),
                    );
                }
            }
        }
    }

    fn conserved_of(&mut self, target: &str, span: Span) -> ConservedSet {
        let (cons, unresolved) = query::conserved(&self.module, &self.catalog, &self.topo, target);
        for msg in unresolved {
            self.unresolved_site(msg, span);
        }
        cons
    }

    /// `T-Ham` charge part: bulk terms have trivial net charge, boundary terms leave only
    /// charge that the proven boundary condensate absorbs; plus the automatic `T-Braid`
    /// cross-check of every syndrome against the excitation map.
    fn check_ham_charges(&mut self, target: &str, span: Span) {
        if self.catalog.families.is_empty() {
            return;
        }
        // An operator that cannot be decomposed is reported by `check_decomposable`.
        let terms = query::ham_terms(&self.module, target).unwrap_or_default();
        for term in terms {
            let insts = match query::term_instances(&self.module, &self.catalog, &term) {
                Ok(insts) => insts,
                Err(msg) => {
                    self.unresolved_site(msg, span);
                    continue;
                }
            };
            let mut reported = false;
            for (row, grade) in insts {
                let region = self.catalog.region_for_y(row);
                let charge = match synth_syndrome_at_row(&self.catalog, &self.topo, &grade, row) {
                    Ok(charge) => charge,
                    Err(e) => {
                        if !reported {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    DiagCode::E0311,
                                    format!(
                                        "the topological charge of term `{}` is undetermined: {e}",
                                        term.name
                                    ),
                                )
                                .with_primary_label(span, "charge absorption cannot be checked"),
                            );
                            reported = true;
                        }
                        continue;
                    }
                };
                let op = OpTy {
                    alg: AlgId(0),
                    herm: Herm::Herm,
                    supp: SuppTemplate {
                        region,
                        sites: Default::default(),
                    },
                    reps: weyl_types::Reps {
                        pauli: grade.clone(),
                        factors: weyl_types::AlgFactors::PAULI,
                        parity: weyl_types::ParitySet::Even,
                        anyon: charge,
                        spacetime: StrictIndices::default(),
                    },
                    frame: weyl_types::OpFrame::Bare,
                };
                if !reported
                    && let Err(d) = check_boundary_charge_absorption(
                        &self.catalog,
                        &self.topo,
                        &term.name,
                        &op,
                        span,
                    )
                {
                    self.diagnostics.push(d);
                    reported = true;
                }
                for fam in &self.catalog.families {
                    for g in grade_elems(&grade) {
                        if let Err(d) =
                            check_syndrome_braiding(&self.catalog, &self.topo, fam, g, region, span)
                            && !self.diagnostics.iter().any(|p| p.message == d.message)
                        {
                            self.diagnostics.push(d);
                        }
                    }
                }
            }
        }
    }

    fn eval_scalar(&self, s: &ScalarExpr, point: &FxHashMap<SmolStr, bool>) -> CoeffAt {
        match s {
            ScalarExpr::Int(n) => {
                if *n == 0 {
                    CoeffAt::Zero
                } else {
                    CoeffAt::NonZero
                }
            }
            ScalarExpr::Neg(inner) => self.eval_scalar(inner, point),
            ScalarExpr::ImagUnit => CoeffAt::NonZero,
            ScalarExpr::Var(name) => self.eval_param(name, point),
            ScalarExpr::Expr(id) => self.eval_scalar_expr(*id, point, 0),
        }
    }

    fn eval_param(&self, name: &SmolStr, point: &FxHashMap<SmolStr, bool>) -> CoeffAt {
        match point.get(name) {
            Some(true) => CoeffAt::Zero,
            Some(false) => CoeffAt::NonZero,
            // A positive integer is non-zero wherever the point lies.
            None if self
                .module
                .symbols
                .get(name)
                .is_some_and(|s| s.kind == Kind::Nat) =>
            {
                CoeffAt::NonZero
            }
            None => CoeffAt::Unknown(name.clone()),
        }
    }

    fn eval_scalar_expr(
        &self,
        id: ExprId,
        point: &FxHashMap<SmolStr, bool>,
        depth: u32,
    ) -> CoeffAt {
        if depth > 64 {
            return CoeffAt::Unknown(SmolStr::new("<expression>"));
        }
        match &self.module.exprs[id] {
            Expr::Number(n) => {
                if *n == 0 {
                    CoeffAt::Zero
                } else {
                    CoeffAt::NonZero
                }
            }
            Expr::ScalarRef(_) if self.module.is_imaginary_unit(id) => CoeffAt::NonZero,
            Expr::ScalarRef(name) => self.eval_param(name, point),
            Expr::Neg(inner) => self.eval_scalar_expr(*inner, point, depth + 1),
            // `x⁰ = 1` even at `x = 0`, and a negative power of zero is a pole.
            Expr::Pow { exp: 0, .. } => CoeffAt::NonZero,
            Expr::Pow { base, exp } => match self.eval_scalar_expr(*base, point, depth + 1) {
                CoeffAt::Zero if *exp < 0 => CoeffAt::Unknown(SmolStr::new("<pole>")),
                other => other,
            },
            Expr::Mul(a, b) => self
                .eval_scalar_expr(*a, point, depth + 1)
                .mul(self.eval_scalar_expr(*b, point, depth + 1)),
            Expr::Div(a, b) => match self.eval_scalar_expr(*b, point, depth + 1) {
                CoeffAt::Zero => CoeffAt::Unknown(SmolStr::new("<pole>")),
                CoeffAt::Unknown(n) => CoeffAt::Unknown(n),
                CoeffAt::NonZero => self.eval_scalar_expr(*a, point, depth + 1),
            },
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                match (
                    self.eval_scalar_expr(*a, point, depth + 1),
                    self.eval_scalar_expr(*b, point, depth + 1),
                ) {
                    (CoeffAt::Zero, other) | (other, CoeffAt::Zero) => other,
                    (CoeffAt::Unknown(n), _) | (_, CoeffAt::Unknown(n)) => CoeffAt::Unknown(n),
                    // Two non-zero values may cancel.
                    _ => CoeffAt::Unknown(SmolStr::new("<sum>")),
                }
            }
            _ => CoeffAt::Unknown(SmolStr::new("<expression>")),
        }
    }

    /// Decide finite Pauli identities, mode identities by CAR/CCR normal ordering,
    /// and symbolic Pauli identities on the reference strip.
    fn check_operator_equations(&mut self) {
        for (lhs, rhs, span) in std::mem::take(&mut self.deferred_equations) {
            if let (Expr::Comm { .. }, Expr::Number(n)) =
                (&self.module.exprs[lhs], &self.module.exprs[rhs])
            {
                self.check_numeric_bracket_claim(lhs, *n, span);
                continue;
            }
            if let (Some(l), Some(r)) = (self.pauli_normalize(lhs), self.pauli_normalize(rhs)) {
                if l != r {
                    self.diagnostics.push(
                        ClaimFailure::Refuted(DiagCode::E0341).diagnostic(
                            "claimed identity does not hold: the two sides have different normal forms",
                        )
                        .with_primary_label(span, "the exact polynomial coefficients differ"),
                    );
                }
                continue;
            }
            let wrap = self.sites_wrap();
            // `pauli`: also decide a claim without modes, whose Pauli factors the mode
            // normal form holds as spin-½ components.
            let decide = |expand: Option<i64>, pauli: bool| {
                super::fermi::under_every_site_order(wrap.clone(), |modes| {
                    if let Some(n) = expand {
                        modes.expand_over(n);
                    }
                    let l = self.fermion_nf(lhs, modes, 0)?;
                    let r = self.fermion_nf(rhs, modes, 0)?;
                    if !(pauli || l.fermionic || r.fermionic) {
                        return None;
                    }
                    // A site the written-out sums cannot stand for (a free symbolic
                    // site, or one off the lattice) got a mode disjoint from every
                    // concrete one, though it may coincide with any of them: neither
                    // equal nor unequal forms decide the claim.
                    if modes.unexpanded {
                        return None;
                    }
                    // Sums kept symbolic are tagged by their domain: equal tagged forms are
                    // the same operator, but unequal ones may still agree once the sums
                    // are written out.
                    if l.summed || r.summed {
                        return (l.poly == r.poly).then_some(true);
                    }
                    modes.equal(&l.poly, &r.poly)
                })
            };
            // A sum is kept symbolic, which cannot bracket its bound site with another;
            // on one lattice of known length it is written out site by site instead, when
            // every other site is concrete and on the lattice.
            let ops = [lhs, rhs].map(|id| {
                self.module
                    .types
                    .get_expr(id)
                    .and_then(|t| t.ty.as_op())
                    .map(|op| self.module.interner.get_op(op).reps.has_modes())
            });
            // A scalar claim (e.g. on an estimate) is no operator identity.
            let operator = ops.iter().any(Option::is_some);
            let modes = ops.iter().any(|m| m == &Some(true));
            let stripped = std::cell::OnceCell::new();
            let strip = || {
                stripped
                    .get_or_init(|| {
                        Some((
                            query::operator_normal_form(&self.module, &self.catalog, lhs).ok()?,
                            query::operator_normal_form(&self.module, &self.catalog, rhs).ok()?,
                        ))
                    })
                    .as_ref()
            };
            let verdicts = decide(None, false)
                .or_else(|| decide(Some(wrap.sites()?), false))
                .or_else(|| {
                    // A Pauli claim the reference strip cannot reduce, such as one on a
                    // family member `A_1`.
                    (operator && !modes && strip().is_none()).then_some(())?;
                    decide(None, true).or_else(|| decide(Some(wrap.sites()?), true))
                });
            if let Some(super::fermi::SiteVerdicts {
                values: verdicts,
                approximate,
            }) = verdicts
            {
                // Some order is realizable, so failing in all of them refutes the claim.
                if approximate && verdicts.contains(&false) && verdicts.contains(&true) {
                    self.diagnostics.push(
                        ClaimFailure::Undecided(ClaimCause::SiteOrder).diagnostic("claimed operator identity is not decided: the sides differ only in relative orders of the parafermion sites that the closed lattice may not realize",
                        )
                        .with_primary_label(span, "undecided on a closed lattice"),
                    );
                } else if verdicts.contains(&false) {
                    let mut diag = ClaimFailure::Refuted(DiagCode::E0341).diagnostic(
                        "claimed operator identity does not hold: the two sides have different normal forms",
                    )
                    .with_primary_label(span, "the sides differ under the canonical (anti)commutation relations");
                    if verdicts.contains(&true) {
                        diag = diag.with_note(
                            "the identity holds for some relative orders of the parafermion sites but not for all; the sites' order is not fixed by the claim",
                        );
                    }
                    self.diagnostics.push(diag);
                }
                continue;
            }
            if let Some(equal) = self.decide_cluster_equation(lhs, rhs) {
                if !equal {
                    self.diagnostics.push(
                        ClaimFailure::Refuted(DiagCode::E0341)
                            .diagnostic(
                                "claimed operator identity does not hold: the two sides have different normal forms",
                            )
                            .with_primary_label(
                                span,
                                "the sides differ on the finite cluster normal form",
                            ),
                    );
                }
                continue;
            }
            // The reference-strip form sees Pauli grades only: dropping a spin, mode or
            // parafermion factor forgets its relations (`(S⁺)^{2S+1} = 0`), so such an
            // identity is neither confirmed nor refuted by it.
            let undecided = |span| {
                ClaimFailure::Undecided(ClaimCause::NormalForm).diagnostic(if modes {
                        "claimed operator identity is not decided: its mode operators have no exact normal form here"
                    } else if operator {
                        "claimed operator identity is not decided: it has no exact normal form here"
                    } else {
                        "claimed identity is not decided: neither side reduces to an exact normal form here"
                    },
                )
                .with_primary_label(span, "identity not decided")
                .with_help(if operator {
                    "the expansion exceeds the normal-form budget or sums over sites; claim it on smaller operators"
                } else {
                    "a scalar identity is decided when both sides reduce to exact polynomials; a summed expectation value is decided as a selection rule `Σ_k ⟨M(k) c† c⟩ = 0`, with any weight inside the bracket"
                })
            };
            if modes {
                self.diagnostics.push(undecided(span));
                continue;
            }
            let Some((l, r)) = strip() else {
                // Not reducible to core words (e.g. a product of sums, or an expectation
                // weighted by a function of the summed momentum): no form decides it,
                // unless it is on an exchange coefficient the `sw.observables` pass decides.
                if !(self.module.depends_on_spin_coefficient(lhs)
                    || self.module.depends_on_spin_coefficient(rhs))
                {
                    self.diagnostics.push(undecided(span));
                }
                continue;
            };
            let differing = l
                .keys()
                .chain(r.keys())
                .find(|k| l.get(*k) != r.get(*k))
                .cloned();
            let Some(word) = differing else {
                continue;
            };
            let show = |nf: &query::OperatorNormalForm| {
                nf.get(&word)
                    .map(|c| c.format_human())
                    .unwrap_or_else(|| "0".to_string())
            };
            self.diagnostics.push(
                ClaimFailure::Refuted(DiagCode::E0341).diagnostic(
                    "claimed operator identity does not hold: the two sides have different normal forms",
                )
                .with_primary_label(span, "the sides differ as operators")
                .with_reasoning(
                    "ClaimEq",
                    Some(span),
                    format!(
                        "coefficient of {}: left side {}, right side {}",
                        query::describe_normal_word(&word),
                        show(l),
                        show(r)
                    ),
                ),
            );
        }
    }

    /// `T-Bdy`: evaluate the Hamiltonian at the declared point, keep the terms that survive,
    /// and derive the condensed anyons from their stabilizer centralizer quotient.
    fn check_condenses(&mut self, claim: &DeferredCondense) {
        let span = claim.span;
        let boundary = claim.boundary.as_str();
        let reject = |code: DiagCode, msg: String, label: &str| {
            Diagnostic::error(code, msg).with_primary_label(span, label.to_string())
        };

        // Declared subgroup.
        let mut ids: Vec<AnyonId> = Vec::new();
        for name in &claim.anyons {
            match self.topo.inner().anyon_by_name(name) {
                Some(id) => ids.push(id),
                None => {
                    self.diagnostics.push(reject(
                        DiagCode::E0360,
                        format!("unknown anyon `{name}` in condensation claim"),
                        "unknown anyon label",
                    ));
                    return;
                }
            }
        }
        let declared = AnyonSubgroup::new(ids);
        let condensation = match weyl_types::CondensationClaim::checked_by(
            &self.topo,
            &declared,
            span,
            |theory, labels, span| {
                let Some(check) = self.host.verify_condensate else {
                    return theory.verify_lagrangian(labels, span);
                };
                match check(theory.inner(), labels) {
                    crate::KernelOutcome::Proved => Ok(()),
                    crate::KernelOutcome::Refuted(e) => {
                        // Preserve the choices on bad input, never override a refutation.
                        theory.verify_lagrangian(labels, span)?;
                        Err(reject(DiagCode::E0360, e, "boundary condensate"))
                    }
                    crate::KernelOutcome::NotRun(reason) => {
                        self.artifacts
                            .open_lean_obligations
                            .push((boundary.into(), reason));
                        theory.verify_lagrangian(labels, span)
                    }
                }
            },
        ) {
            Ok(value) => value,
            Err(diag) => {
                self.diagnostics.push(diag);
                return;
            }
        };

        // The boundary must be a declared end of the strip.
        let Some(region) = self.geom.region_of(boundary) else {
            self.diagnostics.push(
                reject(
                    DiagCode::E0311,
                    format!("`{boundary}` is not a declared boundary, so its condensation cannot be derived"),
                    "unknown boundary",
                )
                .with_help("declare it, e.g. `given ∂Λ : boundary of Λ at y = 0 with dangling edges d_i`"),
            );
            return;
        };
        let is_top = region == TOP;

        if self.catalog.families.is_empty() {
            self.diagnostics.push(
                reject(
                    DiagCode::E0311,
                    format!("cannot derive the condensate of `{boundary}`: no stabilizers are labelled with anyons"),
                    "no excitation map",
                )
                .with_help("declare the excitation map, e.g. `with e ↔ A_v = −1, m ↔ B_p = −1`"),
            );
            return;
        }

        // `at <point> in K` / `at fixed point of K` state the claim about Hamiltonian `K`.
        let default_ham = query::model_hamiltonian(&self.module).unwrap_or_default();
        let mut point: FxHashMap<SmolStr, bool> = FxHashMap::default();
        let scoped = match &claim.place {
            Some(CondensationPlace::FixedPoint(name)) => Some(name.clone()),
            Some(CondensationPlace::Point { point: at, within }) => {
                for (name, value) in at {
                    if let PointValue::Exact(value) = value {
                        point.insert(name.clone(), value.is_zero());
                    }
                }
                within.clone()
            }
            None => None,
        };
        let ham = scoped.clone().unwrap_or_else(|| default_ham.clone());
        // Only a statement about the model's own Hamiltonian refines later charge checks.
        let records = ham == default_ham;
        let terms = match query::ham_terms(&self.module, &ham) {
            Ok(terms) => terms,
            Err(why) => {
                self.diagnostics.push(reject(
                    DiagCode::E0311,
                    format!("cannot derive the condensate of `{boundary}`: {why}"),
                    "the Hamiltonian cannot be evaluated at the fixed point",
                ));
                return;
            }
        };
        if terms.is_empty() {
            self.diagnostics.push(
                reject(
                    DiagCode::E0311,
                    format!("cannot derive the condensate of `{boundary}`: no Hamiltonian `{ham}` is defined"),
                    "no Hamiltonian to evaluate at the fixed point",
                )
                .with_help("define `H` (or claim an operator Hermitian) before claiming a boundary condensation"),
            );
            return;
        }

        // Evaluate each coefficient at θ and combine signed coefficients of identical
        // stabilizers so cancelled terms such as `H₀ - H₀` do not stay active.
        let mut active_by_key: Vec<(String, ActivePatchTerm, Option<crate::sir::ParamPoly>)> =
            Vec::new();
        for term in &terms {
            let mut value = term.coeffs.iter().fold(CoeffAt::NonZero, |acc, c| {
                acc.mul(self.eval_scalar(c, &point))
            });
            for &denom in &term.recip_coeffs {
                match self.eval_scalar_expr(denom, &point, 0) {
                    CoeffAt::Zero => {
                        value = CoeffAt::Unknown(SmolStr::new("<pole>"));
                        break;
                    }
                    CoeffAt::Unknown(n) => {
                        value = CoeffAt::Unknown(n);
                        break;
                    }
                    CoeffAt::NonZero => {}
                }
            }
            match value {
                CoeffAt::Zero => continue,
                CoeffAt::Unknown(param) => {
                    self.diagnostics.push(
                        reject(
                            DiagCode::E0311,
                            format!(
                                "the condensation claim for `{boundary}` does not fix `{param}`, so the coefficient of `{}` is undetermined",
                                term.name
                            ),
                            "parameter point is not fully specified",
                        )
                        .with_reasoning(
                            "T-Bdy",
                            Some(span),
                            format!("`{}` may or may not be present in {ham} at the claimed point", term.name),
                        )
                        .with_help(format!("pin it in the claim, e.g. `at {param} = 0`")),
                    );
                    return;
                }
                CoeffAt::NonZero => {}
            }

            let signed_poly = query::coeff_poly(&self.module, term).map(|mut p| {
                let is_family = matches!(&self.module.exprs[term.body], Expr::Ref { name, .. } if self.family_by_name(name).is_some());
                if !is_family
                    && let Some((weyl_canonical::Phase::MinusOne, _)) =
                        query::pauli_expr_phase(&self.module, term.body)
                {
                    p = crate::sir::ParamPoly {
                        terms: p
                            .terms
                            .into_iter()
                            .map(|(m, c)| (m, -c))
                            .collect(),
                    };
                }
                p
            });
            let push_or_combine =
                |active_by_key: &mut Vec<(
                    String,
                    ActivePatchTerm,
                    Option<crate::sir::ParamPoly>,
                )>,
                 key: String,
                 patch_term: ActivePatchTerm,
                 poly: Option<crate::sir::ParamPoly>| {
                    if let Some((_, _, slot_poly)) =
                        active_by_key.iter_mut().find(|(k, _, _)| *k == key)
                    {
                        if let (Some(a), Some(b)) = (slot_poly.as_ref(), poly.as_ref()) {
                            let mut map: BTreeMap<BTreeMap<SmolStr, u32>, weyl_num::Rational> =
                                BTreeMap::new();
                            for (m, c) in a.terms.iter().chain(b.terms.iter()) {
                                let e = map
                                    .entry(m.clone())
                                    .or_insert_with(weyl_num::Rational::zero);
                                *e = e.clone() + c.clone();
                            }
                            *slot_poly = Some(crate::sir::ParamPoly {
                                terms: map.into_iter().filter(|(_, c)| !c.is_zero()).collect(),
                            });
                        } else {
                            *slot_poly = None;
                        }
                    } else {
                        active_by_key.push((key, patch_term, poly));
                    }
                };

            if let Expr::Ref { name, .. } = &self.module.exprs[term.body]
                && let Some(fam) = self.family_by_name(name)
            {
                let key = format!("fam:{}", fam.name);
                push_or_combine(
                    &mut active_by_key,
                    key,
                    ActivePatchTerm {
                        family: fam.name.clone(),
                        templates_by_region: fam.templates.clone(),
                        y_domain: fam.y_domain,
                    },
                    signed_poly,
                );
                continue;
            }

            // A bare Pauli term that survives at θ must itself be a stabilizer on a boundary row.
            let op = super::get_op_ty(&self.module, term.body);
            let single = op.as_ref().and_then(|o| o.reps.pauli.as_single().cloned());
            let row_region = match &term.domain {
                Some(DomainExpr::Cells(b)) => self.geom.region_of(b),
                _ => None,
            }
            .or(op.as_ref().map(|o| o.supp.region).filter(|r| *r != BULK));
            let unplaced = match &single {
                Some(g) => g
                    .factors
                    .keys()
                    .any(|(_, label)| !self.geom.is_sublattice(label)),
                None => true,
            };
            let (Some(grade), Some(row_region), false) = (single, row_region, unplaced) else {
                self.diagnostics.push(
                    reject(
                        DiagCode::E0311,
                        format!(
                            "term `{}` is present at the claimed point but is not a stabilizer the compiler can place on the lattice",
                            term.name
                        ),
                        "not a solvable stabilizer fixed point",
                    )
                    .with_help("T-Bdy only decides gapped fixed points whose terms are commuting Pauli stabilizers"),
                );
                return;
            };
            let key = format!("bare:{}:{:?}", row_region.0, grade);
            push_or_combine(
                &mut active_by_key,
                key,
                ActivePatchTerm {
                    family: term.name.clone(),
                    templates_by_region: BTreeMap::from([(row_region, grade)]),
                    y_domain: YDomain::SingleRow {
                        at_top: row_region == TOP,
                    },
                },
                signed_poly,
            );
        }
        let active_terms: Vec<ActivePatchTerm> = active_by_key
            .into_iter()
            .filter(|(_, _, poly)| !matches!(poly, Some(p) if p.terms.is_empty()))
            .map(|(_, term, _)| term)
            .collect();

        // Bulk anchors: one bulk stabilizer per anyon-labelled family, on the bulk row.
        let anchor_row = self.bulk_row();
        let mut anchors: Vec<(PauliGrade, AnyonId)> = Vec::new();
        for fam in &self.catalog.families {
            if !matches!(fam.y_domain, YDomain::VertexRows | YDomain::PlaquetteRows) {
                continue;
            }
            if let Some(tmpl) = fam.templates_by_region.get(&BULK) {
                let mut factors = BTreeMap::new();
                let mut ok = true;
                for ((off, sub), &ax) in &tmpl.factors {
                    let Some(y) = off.0[1].checked_add(anchor_row) else {
                        ok = false;
                        break;
                    };
                    factors.insert((CellOffset::new(off.0[0], y), sub.clone()), ax);
                }
                if ok {
                    anchors.push((PauliGrade { factors }, fam.excitation));
                }
            }
        }

        // Patch size from the support radius: circumference above twice the
        // horizontal extent, and the reference height shared with syndrome synthesis.
        let (dx, _) = extents(
            active_terms
                .iter()
                .flat_map(|t| t.templates_by_region.values())
                .chain(anchors.iter().map(|(g, _)| g)),
        );
        let nx = (2 * dx + 2).max(4);
        let w = self.catalog.ref_height_w;

        let patch = BoundaryPatchSpec {
            boundary_name: claim.boundary.clone(),
            is_top,
            n_cells_x: nx,
            height_w: w,
            bottom_region: BOTTOM,
            top_region: TOP,
            bulk_region: BULK,
            active_terms,
            anchor_stabilizers: anchors,
            excluded_opposite_sites: self.geom.boundary_line_sites(!is_top, nx, w),
        };

        match verify_boundary_condensation(condensation, &patch) {
            Ok(derived) => {
                let names: Vec<SmolStr> = derived
                    .elements
                    .iter()
                    .map(|&a| SmolStr::new(self.topo.anyon_name(a)))
                    .collect();
                self.module.verified_condensates.push((
                    ham.clone(),
                    claim.boundary.clone(),
                    names.clone(),
                ));
                if records {
                    self.module
                        .condensates
                        .push((claim.boundary.clone(), names));
                    self.catalog.condensed_boundaries.insert(region, derived);
                }
            }
            Err(diags) => self.diagnostics.extend(diags),
        }
    }
}
