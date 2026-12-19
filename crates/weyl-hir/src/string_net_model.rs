//! Levin–Wen string-net programs: an input fusion category, a honeycomb torus, the edge
//! space `StringNet<𝒞>` and the Hamiltonian `LevinWen(𝒞, Λ)`, read from the declarations
//! of a module.
//!
//! [`recognise`] checks that the declarations fit together and names what is claimed; the
//! exact computation on the torus is run by the compiler driver.

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, Span};

use crate::cohomology_model::applied;
use crate::elaborate::incremental::ModelSteps;
use crate::hir::{
    CellSet, ClaimKind, DefinitionForm, FSymbolEntry, FusionCategoryExpr, GivenIdentity, HirModule,
    Item, ItemId, LatticeCell, LatticeGeometry, LatticeSpec, LatticeSurface, Property, SiteSet,
};
use crate::lattice::Extent;

/// `H ≔ LevinWen(𝒞, Λ)` with everything it refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevinWen {
    /// The name of the Hamiltonian.
    pub name: SmolStr,
    pub category: FusionCategoryExpr,
    pub f_symbols: Vec<FSymbolEntry>,
    /// Where the category is declared.
    pub category_span: Span,
    pub circumference: u32,
    pub height: u32,
    /// Every `dim ground space of H = n`, with where it is claimed.
    pub degeneracies: Vec<(i64, Span)>,
    /// Where the Hamiltonian is defined.
    pub span: Span,
}

/// The string-net declarations of a module.
#[derive(Debug, Clone, Default)]
pub struct StringNetModel {
    pub active: bool,
    /// `None` when the declarations are rejected.
    pub hamiltonian: Option<LevinWen>,
    pub diagnostics: Vec<Diagnostic>,
}

fn error(code: DiagCode, span: Span, text: impl Into<String>) -> Diagnostic {
    Diagnostic::error(code, text.into()).with_primary_label(span, "string-net model")
}

/// Read the string-net model of a program that declares a `StringNet` edge space.
pub(crate) fn recognise(declared: &HirModule, steps: &mut ModelSteps) -> StringNetModel {
    let mut out = StringNetModel {
        active: declared
            .givens()
            .any(|(decl, _)| matches!(decl.identity, GivenIdentity::StringNet { .. })),
        ..Default::default()
    };
    if !out.active {
        return out;
    }
    let reads: Vec<ItemId> = declared
        .items_in_order()
        .filter(|(_, item, _)| !matches!(item, Item::Claim(_)))
        .map(|(id, _, _)| id)
        .collect();
    let whole = declared
        .statements()
        .map(|(_, span)| span)
        .reduce(|seen, span| {
            Span::new(
                span.file,
                seen.start.min(span.start),
                seen.end.max(span.end),
            )
        });
    let read = steps.step(
        ("string-net", None, 0),
        &reads,
        true,
        format!("{reads:?}{whole:?}"),
        || std::sync::Arc::new(configure(declared, whole)),
    );
    let (diagnostics, configured) = &*read;
    out.diagnostics.clone_from(diagnostics);
    let Some(configured) = configured else {
        return out;
    };
    let ham = &configured.name;
    let mut degeneracies = Vec::new();
    let mut seen = std::collections::BTreeMap::new();
    for (id, item, claim_span) in declared.items_in_order() {
        let Item::Claim(decl) = item else { continue };
        for clause in &decl.clauses {
            let nth = seen.entry(id).or_insert(0usize);
            let key = ("string-net", Some(id), *nth);
            *nth += 1;
            let checked = steps.step(key, &[id], false, format!("{clause:?}{ham}"), || {
                claimed(clause, ham)
            });
            match checked {
                Ok(Some(value)) => degeneracies.push((value, claim_span)),
                Ok(None) => {}
                Err(()) => out.diagnostics.push(error(
                    DiagCode::E0370,
                    claim_span,
                    format!("unsupported string-net claim: {clause}"),
                )),
            }
        }
    }
    if out.diagnostics.is_empty() {
        out.hamiltonian = Some(LevinWen {
            degeneracies,
            ..configured.clone()
        });
    }
    out
}

/// What a claim about the Hamiltonian `ham` states: a ground-space dimension, a property
/// the model has by construction, or nothing the model checks.
fn claimed(clause: &ClaimKind, ham: &SmolStr) -> Result<Option<i64>, ()> {
    match clause {
        ClaimKind::Property {
            targets,
            properties,
        } if matches!(targets.as_slice(), [target] if target.is_name(ham))
            && matches!(properties.as_slice(), [Property::Hermitian]) =>
        {
            Ok(None)
        }
        ClaimKind::Commutation { of, under: None } if of == ham => Ok(None),
        ClaimKind::GroundSpace { of, dimension } if of == ham => dimension
            .integer()
            .and_then(|n| i64::try_from(n).ok())
            .map(Some)
            .ok_or(()),
        _ => Err(()),
    }
}

/// The Hamiltonian the declarations other than claims set up, without its claimed
/// degeneracies, or why they do not fit together.
fn configure(declared: &HirModule, whole: Option<Span>) -> (Vec<Diagnostic>, Option<LevinWen>) {
    let mut lattice: Option<(SmolStr, u32, u32)> = None;
    let mut data: Option<(SmolStr, FusionCategoryExpr, Vec<FSymbolEntry>, Span)> = None;
    let mut space: Option<(SmolStr, SmolStr, SiteSet, Span)> = None;
    let mut definition = None;
    let mut out = StringNetModel::default();
    for (item, span) in declared.statements() {
        match item {
            Item::Given(decl) => {
                for name in &decl.names {
                    match &decl.identity {
                        GivenIdentity::FusionCategory {
                            category,
                            f_symbols,
                        } => {
                            if data.is_some() {
                                out.diagnostics.push(error(
                                    DiagCode::E0370,
                                    span,
                                    "declare one input fusion category",
                                ));
                            } else {
                                data =
                                    Some((name.clone(), category.clone(), f_symbols.clone(), span));
                            }
                        }
                        GivenIdentity::Lattice(LatticeSpec {
                            cell: Some(LatticeCell::Honeycomb),
                            geometry:
                                LatticeGeometry::Extended {
                                    surface: Some(LatticeSurface::Torus),
                                    circumference,
                                    height,
                                    ..
                                },
                            ..
                        }) => {
                            let positive = |extent: &Option<Extent>| match extent {
                                Some(Extent::Fixed(n)) => u32::try_from(*n).ok().filter(|n| *n > 0),
                                _ => None,
                            };
                            if lattice.is_some() {
                                out.diagnostics.push(error(
                                    DiagCode::E0201,
                                    span,
                                    "declare one honeycomb torus",
                                ));
                            } else if let Some((lx, ly)) =
                                positive(circumference).zip(positive(height))
                            {
                                lattice = Some((name.clone(), lx, ly));
                            } else {
                                out.diagnostics.push(error(
                                    DiagCode::E0201,
                                    span,
                                    "torus dimensions must be positive integer literals",
                                ));
                            }
                        }
                        GivenIdentity::StringNet { category, on_sites } => {
                            if space.is_some() {
                                out.diagnostics.push(error(
                                    DiagCode::E0370,
                                    span,
                                    "declare one string-net state space",
                                ));
                            } else {
                                space =
                                    Some((name.clone(), category.clone(), on_sites.clone(), span));
                            }
                        }
                        other => out.diagnostics.push(error(
                            DiagCode::E0370,
                            span,
                            format!(
                                "unsupported string-net declaration: `{name}` is {}",
                                other.noun()
                            ),
                        )),
                    }
                }
            }
            Item::Define(decl) => {
                let ([head], DefinitionForm::Expression(body)) =
                    (decl.heads.as_slice(), &decl.form)
                else {
                    out.diagnostics.push(error(
                        DiagCode::E0370,
                        span,
                        "expected a LevinWen Hamiltonian definition",
                    ));
                    continue;
                };
                if definition.is_some() {
                    out.diagnostics.push(error(
                        DiagCode::E0370,
                        span,
                        "declare one LevinWen Hamiltonian",
                    ));
                } else {
                    definition = Some((SmolStr::new(head.to_string()), body.clone(), span));
                }
            }
            Item::Claim(_) => {}
            _ => out.diagnostics.push(error(
                DiagCode::E0370,
                span,
                "statement is not supported in a finite string-net model",
            )),
        }
    }
    if !out.diagnostics.is_empty() {
        return (out.diagnostics, None);
    }
    let (
        Some((lat, circumference, height)),
        Some((cat, category, f_symbols, category_span)),
        Some((field, space_category, space_sites, space_span)),
        Some((ham, body, span)),
    ) = (lattice, data, space, definition)
    else {
        if let Some(whole) = whole {
            out.diagnostics.push(error(
                DiagCode::E0370,
                whole,
                "declare a fusion category, honeycomb torus, StringNet edge space, and LevinWen Hamiltonian",
            ));
        }
        return (out.diagnostics, None);
    };
    if [&lat, &cat, &ham, &field]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        != 4
    {
        out.diagnostics.push(error(
            DiagCode::E0370,
            span,
            "fusion category, lattice, state space and Hamiltonian must have distinct names",
        ));
        return (out.diagnostics, None);
    }
    if space_category != cat || space_sites != SiteSet::new(CellSet::Edges, lat.as_str()) {
        out.diagnostics.push(error(
            DiagCode::E0370,
            space_span,
            "StringNet must reference the declared category and lattice",
        ));
    }
    if !matches!(
        applied(&body, "LevinWen"),
        Some([category, lattice]) if category.is_name(&cat) && lattice.is_name(&lat)
    ) {
        out.diagnostics.push(error(
            DiagCode::E0370,
            span,
            "expected LevinWen(category, lattice) using the declared names",
        ));
    }
    if !out.diagnostics.is_empty() {
        return (out.diagnostics, None);
    }
    let hamiltonian = LevinWen {
        name: ham,
        category,
        f_symbols,
        category_span,
        circumference,
        height,
        degeneracies: Vec::new(),
        span,
    };
    (out.diagnostics, Some(hamiltonian))
}
