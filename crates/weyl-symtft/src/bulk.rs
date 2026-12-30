//! Condensations and dualities of modular bulks: the only place that decides whether one is
//! admissible and how it acts.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;
use weyl_core::{
    AlgebraSummand, Bulk, Carrier, CoreModule, CoreRealize, CoreTheory, CoreTransform, LeanCheck,
    Obj, TransformKind, TransformVerdict, TransformVerdicts, VerifiedTransform, format_algebra,
};
use weyl_group::FinGroup;
use weyl_num::Cyclotomic;
use weyl_topo::condensation::{
    BranchingRealization, CandidateError, ModularCategory, ModularClaim, VerifiedLagrangian,
};
use weyl_topo::fusion::ascii_label;

use crate::category::fusion_data;

/// What Weyl computed about a SymTFT condensation or duality transform, from exact modular data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymTftAnalysis {
    pub transform: String,
    pub bulk_theory: String,
    pub target_theory: String,
    pub kind: String,
    pub algebra: Vec<String>,
    pub admissible: bool,
    /// Weyl did not decide the transform; it is then not admissible either.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub undetermined: bool,
    pub lean: LeanCheck,
    pub bulk_anyon_count: usize,
    pub lagrangian_algebra_count: usize,
    pub boundary_category: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_simples: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branching_map: Vec<String>,
    #[serde(default)]
    pub non_invertible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realization: Option<String>,
    pub detail: String,
}

impl SymTftAnalysis {
    /// The initial judgment is also the starting point for a repeat audit.
    pub fn pending_check() -> LeanCheck {
        LeanCheck::unchecked(["the whole analysis"])
    }
}

/// Everything this crate has to say about the transforms of a module.
#[derive(Debug, Clone, Default)]
pub struct SymTftFindings {
    /// One report per condensation or duality, in declaration order.
    pub reports: Vec<SymTftAnalysis>,
    /// How each of them may be carried out.
    pub verdicts: TransformVerdicts,
    /// The modular data behind the reports, for a checker.
    pub instances: Vec<ModularInstance>,
}

/// A bulk and what `reports`, by index, claim about its modular data.
#[derive(Debug, Clone)]
pub struct ModularInstance {
    /// Clones share the exact modular table and its construction. A new
    /// allocation (including Arc::make_mut) is a different proof input.
    pub category: Arc<ModularCategory>,
    pub claims: Vec<(usize, ModularClaim)>,
}

const MAX_DOUBLE_ORDER: u32 = 32;
const MAX_TWISTED_DOUBLE_ORDER: u32 = 16;

/// The modular category of a declared bulk.
fn modular_category(bulk: &Bulk) -> Result<ModularCategory, String> {
    match bulk {
        Bulk::Double { group, cocycle } => {
            let g = FinGroup::named(group)
                .ok_or_else(|| format!("unknown finite group `{group}` for a Drinfeld center"))?;
            let (bound, what) = if cocycle.is_empty() {
                (MAX_DOUBLE_ORDER, "quantum double")
            } else {
                (MAX_TWISTED_DOUBLE_ORDER, "twisted quantum double")
            };
            if g.order > bound {
                return Err(format!(
                    "the {what} of `{group}` has group order {}; bounded to ≤ {bound}",
                    g.order
                ));
            }
            if cocycle.is_empty() {
                ModularCategory::from_quantum_double(g)
            } else {
                ModularCategory::from_twisted_double(g, cocycle)
            }
        }
        Bulk::Center(category) => {
            ModularCategory::from_chiral_double(&category.to_string(), fusion_data(category)?)
        }
    }
}

/// `D(Z_n)` without a twist, where a duality exchanging boundaries is Kramers–Wannier.
fn is_cyclic_double(bulk: &Bulk) -> bool {
    matches!(bulk, Bulk::Double { group, cocycle } if cocycle.is_empty()
        && FinGroup::named(group).is_some_and(|g| g.is_abelian() && g.exponent() == g.order))
}

enum ImageError {
    Mismatch(String),
    Open(String),
}

#[derive(Default)]
struct Image {
    units: u32,
    summands: BTreeMap<SmolStr, u32>,
    unsupported: bool,
}

impl Image {
    fn add(&mut self, obj: &Obj) {
        match obj {
            Obj::Unit => self.units += 1,
            Obj::Named(name) => *self.summands.entry(name.clone()).or_default() += 1,
            Obj::DirectSum(a, b) => {
                self.add(a);
                self.add(b);
            }
            _ => self.unsupported = true,
        }
    }
}

/// Realizations `source -> target`, wherever they are declared.
fn realizations<'a>(
    module: &'a CoreModule,
    source: &'a str,
    target: &'a str,
) -> impl Iterator<Item = &'a CoreRealize> {
    module
        .realizations()
        .filter(move |r| r.source_theory == source && r.target_theory == target)
}

/// Match every declared image using a single injection of the target's
/// visible simples into the boundary labels. A different choice per row
/// could incorrectly identify two distinct simples with the same name.
fn realizes(
    functor: &CoreRealize,
    bulk: &CoreTheory,
    mc: &ModularCategory,
    lag: &VerifiedLagrangian,
) -> Result<BranchingRealization, ImageError> {
    use ImageError::{Mismatch, Open};
    let name = &functor.name;
    let mut rows = Vec::new();
    let mut visible = BTreeSet::new();
    let mut unknown = None;
    for (anyon, image) in &functor.obj_map {
        let Some(i) = mc.resolve_anyon(anyon) else {
            unknown = Some(format!(
                "realization `{name}` has an unrecognized bulk label `{anyon}`"
            ));
            continue;
        };
        let mut row = Image::default();
        row.add(&image.normalize_monoidal());
        let expected = lag.multiplicities[i];
        let found = row.units;
        if expected == 0 && found > 0 {
            return Err(Mismatch(format!(
                "realization `{name}` maps confined bulk anyon `{anyon}` (K = 0) to a sum containing the boundary vacuum unit"
            )));
        }
        if found > expected || (!row.unsupported && found < expected) {
            return Err(Mismatch(format!(
                "realization `{name}` maps condensed bulk anyon `{anyon}` (K = {expected}) to `{image:?}` with {found} unit summands"
            )));
        }
        if row.unsupported {
            unknown = Some(format!(
                "realization `{name}` needs a decomposition of the image of `{anyon}` into simple summands"
            ));
        }
        visible.extend(row.summands.keys().cloned());
        rows.push((i, row));
    }
    if functor.obj_map.is_empty() {
        return Err(Open(format!(
            "realization `{name}` declares no anyon images"
        )));
    }
    for anyon in &bulk.objects {
        if !functor.obj_map.contains_key(anyon)
            && let Some(i) = mc.resolve_anyon(anyon)
            && i != 0
            && lag.multiplicities[i] > 0
        {
            return Err(Mismatch(format!(
                "realization `{name}` omits condensed bulk anyon `{anyon}` (K = {}), leaving it uncondensed",
                lag.multiplicities[i]
            )));
        }
    }
    if let Some(reason) = unknown {
        return Err(Open(reason));
    }
    let boundary = &lag.boundary;
    if !boundary.branching_complete {
        return Err(Open(format!(
            "realization `{name}` requires the complete branching matrix"
        )));
    }

    // Reserve the explicit column names before assigning aliases. Columns
    // with identical counts on *all* visible rows are interchangeable here.
    let mut used = vec![false; boundary.simple_objects.len()];
    used[0] = true;
    let mut labels = vec![0];
    let mut aliases = Vec::new();
    let mismatch = || {
        Mismatch(format!(
            "realization `{name}` disagrees with the branching of {} under every common labeling of its boundary simples",
            boundary.name
        ))
    };
    let matches = |label: &SmolStr, j: usize| {
        rows.iter().all(|(i, row)| {
            row.summands.get(label).copied().unwrap_or(0) == boundary.branching[*i][j]
        })
    };
    for label in &visible {
        if let Some(j) = boundary
            .simple_objects
            .iter()
            .position(|s| ascii_label(s) == ascii_label(label))
        {
            if used[j] || !matches(label, j) {
                return Err(mismatch());
            }
            used[j] = true;
            labels.push(j);
        } else {
            aliases.push((labels.len(), label));
            labels.push(0);
        }
    }
    for (index, label) in aliases {
        let j = (1..used.len())
            .find(|&j| !used[j] && matches(label, j))
            .ok_or_else(mismatch)?;
        used[j] = true;
        labels[index] = j;
    }
    if rows.iter().any(|(i, _)| {
        boundary.branching[*i]
            .iter()
            .enumerate()
            .any(|(j, &k)| k != 0 && !used[j])
    }) {
        return Err(mismatch());
    }
    let images = rows
        .into_iter()
        .map(|(i, row)| {
            let counts = std::iter::once(row.units)
                .chain(
                    visible
                        .iter()
                        .map(|x| row.summands.get(x).copied().unwrap_or(0)),
                )
                .collect();
            (i, counts)
        })
        .collect();
    Ok(BranchingRealization { labels, images })
}

struct Finding {
    report: SymTftAnalysis,
    verdict: TransformVerdict,
    /// What the report claims about the modular data, if that is what decided it.
    claim: Option<ModularClaim>,
}

impl Finding {
    fn claiming(self, claim: Option<ModularClaim>) -> Self {
        Self { claim, ..self }
    }
}

/// One transform of a modular bulk under examination.
struct Case<'a> {
    module: &'a CoreModule,
    transform: &'a CoreTransform,
    kind: String,
    algebra: Vec<String>,
    counts: (usize, usize),
}

impl Case<'_> {
    fn report(self, admissible: bool, boundary: &str, detail: String) -> SymTftAnalysis {
        SymTftAnalysis {
            transform: self.transform.name.to_string(),
            bulk_theory: self.transform.input_theory.to_string(),
            target_theory: self.transform.output_theory.to_string(),
            kind: self.kind,
            algebra: self.algebra,
            admissible,
            undetermined: false,
            bulk_anyon_count: self.counts.0,
            lagrangian_algebra_count: self.counts.1,
            boundary_category: boundary.to_string(),
            boundary_simples: Vec::new(),
            branching_map: Vec::new(),
            non_invertible: false,
            lean: SymTftAnalysis::pending_check(),
            realization: None,
            detail,
        }
    }

    fn candidate_error(self, kind: &str, mc: &ModularCategory, error: CandidateError) -> Finding {
        let (reason, claim) = match error {
            CandidateError::Undetermined(reason) => return self.undetermined(reason),
            CandidateError::Obstructed(reason) => (reason, None),
            CandidateError::Refuted(reason, claim) => (reason, Some(claim)),
        };
        let detail = format!("{kind} obstruction in {}: {reason}", mc.name);
        self.obstructed("OBSTRUCTED", detail).claiming(claim)
    }

    fn undetermined(self, detail: String) -> Finding {
        let mut report = self.report(false, "UNDETERMINED", detail.clone());
        report.undetermined = true;
        Finding {
            verdict: TransformVerdict::Undetermined(detail),
            report,
            claim: None,
        }
    }

    fn obstructed(self, boundary: &str, detail: String) -> Finding {
        Finding {
            verdict: TransformVerdict::Obstructed(detail.clone()),
            report: self.report(false, boundary, detail),
            claim: None,
        }
    }
}

/// Examine every condensation and duality of `module` against the exact modular data of the
/// bulk it is declared on.
pub fn analyze_core_module(module: &CoreModule) -> SymTftFindings {
    let mut categories: BTreeMap<&str, Result<ModularCategory, String>> = BTreeMap::new();
    let mut claims: BTreeMap<&str, Vec<(usize, ModularClaim)>> = BTreeMap::new();
    let mut findings = SymTftFindings::default();
    for transform in &module.global_transforms {
        let (kind, algebra) = match &transform.kind {
            TransformKind::Condense { algebra } => (
                "condense".to_string(),
                algebra.iter().map(ToString::to_string).collect(),
            ),
            TransformKind::Dual { realization } => match realization {
                Some(name) => (format!("dual:{name}"), vec![name.to_string()]),
                None => ("dual".to_string(), Vec::new()),
            },
            _ => continue,
        };
        let case = Case {
            module,
            transform,
            kind,
            algebra,
            counts: (0, 0),
        };
        // A transform of an unknown theory is reported by the checker.
        let Some(theory) = module.theories.get(&transform.input_theory) else {
            continue;
        };
        let finding = match &theory.carrier {
            None => case.obstructed(
                "UNVERIFIED",
                format!(
                    "theory `{}` declares no bulk, so nothing establishes this transform; declare `carrier drinfeld(G)`, `carrier double(C)`, or use `realize`",
                    theory.name
                ),
            ),
            Some(Carrier::Fusion(category)) => case.obstructed(
                "UNVERIFIED",
                format!(
                    "`{}` is carried by the fusion category {category}, which is not a bulk modular Drinfeld center",
                    theory.name
                ),
            ),
            Some(Carrier::Bulk(bulk)) => {
                match categories
                    .entry(theory.name.as_str())
                    .or_insert_with(|| modular_category(bulk))
                {
                    Err(reason) => case.undetermined(reason.clone()),
                    Ok(mc) => {
                        let case = Case {
                            counts: (mc.anyon_names.len(), mc.lagrangians.len()),
                            ..case
                        };
                        match &transform.kind {
                            TransformKind::Condense { algebra } => {
                                condensation(case, theory, mc, algebra)
                            }
                            TransformKind::Dual { realization } => {
                                duality(case, theory, bulk, mc, realization.as_ref())
                            }
                            _ => unreachable!("other transforms were skipped"),
                        }
                    }
                }
            }
        };
        findings
            .verdicts
            .insert(transform.name.clone(), finding.verdict);
        if let Some(claim) = finding.claim {
            claims
                .entry(theory.name.as_str())
                .or_default()
                .push((findings.reports.len(), claim));
        }
        findings.reports.push(finding.report);
    }
    findings.instances = categories
        .into_iter()
        .filter_map(|(theory, category)| {
            Some(ModularInstance {
                claims: claims.remove(theory)?,
                category: Arc::new(category.ok()?),
            })
        })
        .collect();
    findings
}

fn condensation(
    case: Case<'_>,
    theory: &CoreTheory,
    mc: &ModularCategory,
    algebra: &[AlgebraSummand],
) -> Finding {
    let summands: Vec<(&str, u32)> = algebra
        .iter()
        .map(|s| (s.name.as_str(), s.multiplicity))
        .collect();
    let mut lag = match mc.verify_condensation(&summands) {
        Ok(lag) => lag,
        Err(error) => return case.candidate_error("exact condensation", mc, error),
    };
    let transform = case.transform;
    let mut functor = None;
    let mut mismatch = None;
    let mut unresolved = None;
    for candidate in realizations(
        case.module,
        &transform.input_theory,
        &transform.output_theory,
    ) {
        match realizes(candidate, theory, mc, &lag) {
            Ok(images) => {
                lag.realization = Some(images);
                functor = Some(candidate.name.clone());
                break;
            }
            Err(ImageError::Mismatch(reason)) => mismatch = mismatch.or(Some(reason)),
            Err(ImageError::Open(reason)) => unresolved = unresolved.or(Some(reason)),
        }
    }
    if functor.is_none()
        && let Some(reason) = unresolved
    {
        return case.undetermined(reason);
    }
    if let (None, Some(reason)) = (&functor, mismatch) {
        let mut finding = case.obstructed(
            "REALIZATION_MISMATCH",
            format!("exact condensation realization obstruction: {reason}"),
        );
        finding.report.boundary_simples = lag.boundary.simple_objects;
        finding.report.non_invertible = lag.boundary.non_invertible;
        return finding;
    }
    let verdict = match &functor {
        Some(realization) => TransformVerdict::Verified(VerifiedTransform::Functor {
            realization: realization.clone(),
        }),
        // In a pointed bulk a condensed anyon is a copy of the vacuum. Otherwise it only
        // contains one, and the rest of its image has to be declared.
        None if mc.is_pointed() => TransformVerdict::Verified(VerifiedTransform::Quotient {
            condensed: theory
                .objects
                .iter()
                .filter_map(|name| {
                    let k = lag.multiplicities[mc.resolve_anyon(name)?];
                    (k > 0).then(|| (name.clone(), k))
                })
                .collect(),
        }),
        None => TransformVerdict::Undetermined(format!(
            "condensing {} in the non-abelian bulk `{}` requires an explicit `realize` functor specifying the exact boundary branching images",
            format_algebra(algebra),
            theory.name
        )),
    };
    let complete = lag.boundary.branching_complete;
    let branching_map = mc
        .anyon_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let k = lag.multiplicities[i];
            if !complete && mc.dims[i] == Cyclotomic::from_i64(mc.n, i64::from(k)) {
                if k == 1 {
                    format!("{name} -> 1")
                } else {
                    format!("{name} -> {k}*1")
                }
            } else {
                format!("{name} -> {}", lag.boundary.format_image(i))
            }
        })
        .collect();
    let detail = format!(
        "candidate Lagrangian algebra {} (d_A = {}, bosonic θ = +1, S·K = K) computed in {} ({} anyons, {} Lagrangian candidates); proposed Mod_A = {} ({}){}",
        lag.label,
        lag.quantum_dim,
        mc.name,
        case.counts.0,
        case.counts.1,
        lag.boundary.name,
        if lag.boundary.non_invertible {
            "non-invertible symmetry"
        } else {
            "invertible symmetry"
        },
        if complete {
            ""
        } else {
            "; non-vacuum branching multiplicities uncomputed for non-abelian intermediate subgroup"
        }
    );
    Finding {
        verdict,
        claim: Some(ModularClaim::Lagrangian(Box::new(lag.clone()))),
        report: SymTftAnalysis {
            boundary_simples: lag.boundary.simple_objects,
            branching_map,
            non_invertible: lag.boundary.non_invertible,
            realization: functor.map(|name| name.to_string()),
            ..case.report(true, &lag.boundary.name, detail)
        },
    }
}

/// The anyon permutation a functor `bulk -> bulk` declares.
fn declared_permutation(
    functor: &CoreRealize,
    mc: &ModularCategory,
) -> Result<Vec<(String, String)>, String> {
    functor
        .obj_map
        .iter()
        .map(|(anyon, image)| match image.normalize_monoidal() {
            Obj::Named(name) => Ok((anyon.to_string(), name.to_string())),
            Obj::Unit => Ok((anyon.to_string(), mc.anyon_names[0].clone())),
            other => Err(format!(
                "realization `{}` maps simple bulk anyon `{anyon}` to non-simple object `{other:?}`",
                functor.name
            )),
        })
        .collect()
}

fn duality(
    case: Case<'_>,
    theory: &CoreTheory,
    bulk: &Bulk,
    mc: &ModularCategory,
    realization: Option<&SmolStr>,
) -> Finding {
    let transform = case.transform;
    let label = realization.map_or_else(
        || "the boundary-exchanging duality".to_string(),
        |name| format!("`{name}`"),
    );
    if transform.input_theory != transform.output_theory {
        let detail = format!(
            "duality obstruction: {label} must be a braided autoequivalence of the same bulk theory (`{}` != `{}`)",
            transform.input_theory, transform.output_theory
        );
        return case.obstructed("OBSTRUCTED", detail);
    }
    let declared = match realization {
        None => None,
        Some(name) => {
            let Some(functor) =
                realizations(case.module, &theory.name, &theory.name).find(|r| r.name == *name)
            else {
                let detail = format!(
                    "unrecognized duality {label} on {}: declare `realize {name} : {bulk} -> {bulk}` with its anyon permutation so that S and T invariance can be verified, or write `dual` without a name for the boundary-exchanging autoequivalence",
                    mc.name,
                    bulk = theory.name
                );
                return case.obstructed("UNVERIFIED", detail);
            };
            match declared_permutation(functor, mc) {
                Ok(pairs) => Some(pairs),
                Err(reason) => {
                    return case.obstructed("OBSTRUCTED", format!("duality obstruction: {reason}"));
                }
            }
        }
    };
    let name = realization.map_or("dual", SmolStr::as_str);
    let ver = match mc.verify_duality(name, declared.as_deref()) {
        Ok(ver) => ver,
        Err(error) => return case.candidate_error("duality", mc, error),
    };
    let moves: Vec<String> = ver
        .perm
        .iter()
        .enumerate()
        .filter(|(a, image)| a != *image)
        .map(|(a, image)| format!("{} -> {}", mc.anyon_names[a], mc.anyon_names[*image]))
        .collect();
    if moves.is_empty() {
        let detail = format!(
            "duality obstruction in {}: {label} acts trivially on every anyon and is no duality",
            mc.name
        );
        return case.obstructed("OBSTRUCTED", detail);
    }
    let boundary_moves: Vec<String> = ver
        .induced_boundary_map
        .iter()
        .map(|(a, b)| format!("{a} -> {}", b.as_deref().unwrap_or("<unlisted>")))
        .collect();
    let exchanged = ver
        .induced_boundary_map
        .iter()
        .find_map(|(a, b)| b.as_deref().filter(|&b| b != a).map(|b| (a.as_str(), b)));
    let boundary_category = match exchanged {
        Some((a, b)) if is_cyclic_double(bulk) => format!("{a} <-> {b} (Kramers-Wannier)"),
        _ => boundary_moves.join(", "),
    };
    let detail = format!(
        "candidate braided autoequivalence {label} of {} computed on the modular S and T matrices (action: {}; boundaries: {})",
        mc.name,
        moves.join(", "),
        boundary_moves.join(", ")
    );
    let verdict = match realization {
        Some(name) => TransformVerdict::Verified(VerifiedTransform::Functor {
            realization: name.clone(),
        }),
        None => TransformVerdict::Undetermined(format!(
            "{label} of `{}` is admissible, but its action on generators requires an explicit `realize` functor",
            theory.name
        )),
    };
    Finding {
        verdict,
        claim: Some(ModularClaim::Symmetry(ver.perm)),
        report: SymTftAnalysis {
            algebra: moves,
            branching_map: boundary_moves,
            non_invertible: mc.lagrangians.iter().any(|l| l.boundary.non_invertible),
            ..case.report(true, &boundary_category, detail)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn realization(name: &str, rows: Vec<(&str, Obj)>) -> CoreRealize {
        CoreRealize {
            name: name.into(),
            source_theory: "Bulk".into(),
            target_theory: "Bdy".into(),
            obj_map: rows.into_iter().map(|(x, y)| (x.into(), y)).collect(),
            gen_map: BTreeMap::new(),
        }
    }

    fn analyze(algebra: &str, objects: &[&str], realizations: Vec<CoreRealize>) -> SymTftFindings {
        let bulk = CoreTheory {
            name: "Bulk".into(),
            carrier: Some(Carrier::Bulk(Bulk::double("S3", vec![]))),
            objects: objects.iter().map(|&s| s.into()).collect(),
            ..Default::default()
        };
        analyze_core_module(&CoreModule {
            theories: BTreeMap::from([(bulk.name.clone(), bulk)]),
            global_realizations: realizations,
            global_transforms: vec![CoreTransform {
                name: "T".into(),
                input_theory: "Bulk".into(),
                output_theory: "Bdy".into(),
                preconditions: vec![],
                grade: weyl_types::Err::exact(),
                kind: TransformKind::Condense {
                    algebra: vec![AlgebraSummand {
                        name: algebra.into(),
                        multiplicity: 1,
                    }],
                },
            }],
            ..Default::default()
        })
    }

    #[test]
    fn magnetic_branching_checks_the_whole_image() {
        let short = realization("Short", vec![("F", Obj::Unit)]);
        let wrong = realization(
            "Wrong",
            vec![("F", Obj::direct_sum(Obj::Unit, Obj::named("eps")))],
        );
        for bad in [&short, &wrong] {
            let r = analyze("A_Rep", &["F"], vec![bad.clone()]);
            assert_eq!(r.reports[0].boundary_category, "REALIZATION_MISMATCH");
        }
        let good = realization(
            "Correct",
            vec![("F", Obj::direct_sum(Obj::named("sigma"), Obj::Unit))],
        );
        let r = analyze("A_Rep", &["F"], vec![short, wrong, good]);
        assert_eq!(r.reports[0].realization.as_deref(), Some("Correct"));
        let instance = &r.instances[0];
        let ModularClaim::Lagrangian(lag) = &instance.claims[0].1 else {
            panic!()
        };
        let w = lag.realization.as_ref().unwrap();
        assert_eq!(
            w.images,
            vec![(instance.category.resolve_anyon("F").unwrap(), vec![1, 1])]
        );
        assert_eq!(w.labels[0], 0);
        assert_eq!(lag.boundary.simple_objects[w.labels[1]], "σ");
        assert!(
            instance
                .category
                .lagrangians
                .iter()
                .all(|a| a.realization.is_none())
        );
    }

    #[test]
    fn all_rows_share_the_same_injection() {
        let magnetic = |second| {
            realization(
                "Two",
                vec![("B", Obj::named("x")), ("C", Obj::named(second))],
            )
        };
        let conflict = analyze("A_Rep", &["B", "C"], vec![magnetic("x")]);
        assert!(!conflict.reports[0].admissible);
        let valid = analyze("A_Rep", &["B", "C"], vec![magnetic("y")]);
        assert!(valid.reports[0].admissible);
        // The two transposition rows have the same three summands.
        let image = |z| {
            Obj::direct_sum(
                Obj::named("a"),
                Obj::direct_sum(Obj::named("b"), Obj::named(z)),
            )
        };
        let electric = |z| realization("Electric", vec![("E", image("c")), ("F", image(z))]);
        let valid = analyze("A_Vec", &["E", "F"], vec![electric("c")]);
        assert!(valid.reports[0].admissible);
        for z in ["b", "d"] {
            let bad = analyze("A_Vec", &["E", "F"], vec![electric(z)]);
            assert!(!bad.reports[0].admissible);
        }
    }

    #[test]
    fn missing_and_unsupported_images_remain_undetermined() {
        for rows in [
            vec![],
            vec![("F", Obj::tensor(Obj::named("x"), Obj::named("y")))],
        ] {
            let r = analyze("A_Rep", &["F"], vec![realization("Partial", rows)]);
            assert!(r.reports[0].undetermined);
            assert!(!r.reports[0].lean.is_complete());
            assert!(matches!(
                r.verdicts.get("T"),
                Some(TransformVerdict::Undetermined(_))
            ));
        }
    }
}
