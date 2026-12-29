//! Concrete cylinder constructors in the Hamiltonian family. These are
//! ordinary applications in the existing expression grammar. Abstract
//! group and gauge programs have already been dispatched by Model::read.
use super::*;
use weyl_group::FinGroup;
use weyl_syntax::ast::statement::{self as ast_stmt, DefinitionBody, Truncation};
#[derive(Debug, Clone)]
pub struct DoubleBoundary {
    pub group: FinGroup,
    pub subgroup: Vec<u32>,
    pub j: u32,
    pub x: SmolStr,
    pub kappa: SmolStr,
    pub effective: SmolStr,
    pub density: SmolStr,
    pub dispersion: SmolStr,
    pub gap: SmolStr,
    pub pure: u32,
    pub total: u32,
    pub compare: Option<u32>,
}
fn application<'a>(term: &'a Term, name: &str) -> Option<&'a [Term]> {
    match term {
        Term::Apply {
            head,
            args,
            square: false,
        } if head.is_name(name) => Some(args),
        _ => None,
    }
}
const CYLINDER: &str = "doubleCylinder";
pub(super) fn elaborate(root: &SyntaxNode, file: FileId) -> Option<ElaborateResult> {
    let stmt = root.children().into_iter().find(|s| {
        if s.kind() != SyntaxKind::DefineStmt {
            return false;
        }
        let Some(def) = ast_stmt::definition(s) else {
            return false;
        };
        let DefinitionBody::Expression(v) = def.body else {
            return false;
        };
        application(&v.term, CYLINDER).is_some()
    })?;
    let mut elab = declared_elaborator(root, file);
    if elab.module.symbols.get(CYLINDER).is_some() {
        return None;
    }
    match read(&mut elab) {
        Ok(spec) => elab.module.double_boundary = Some(spec),
        Err(message) => elab.diagnostics.push(
            Diagnostic::error(DiagCode::E0412, message)
                .with_primary_label(stmt.span(file), "double cylinder"),
        ),
    }
    Some(ElaborateResult {
        module: elab.module,
        diagnostics: elab.diagnostics,
    })
}
fn read(elab: &mut Elaborator) -> Result<DoubleBoundary, String> {
    let mut defs = Vec::new();
    let mut expansions = vec![];
    let mut comparisons = vec![];
    let mut params = vec![];
    for (s, id) in &elab.stmt_item_ids {
        if s.kind() == SyntaxKind::ModelStmt {
            continue;
        }
        let id = id.ok_or("malformed double boundary declaration")?;
        match &elab.module.items[id] {
            Item::Given(g) if matches!(g.identity, GivenIdentity::SmallParameter(None)) => {
                params.extend(g.names.iter().cloned())
            }
            Item::Define(d) => {
                let def = ast_stmt::definition(s).ok_or("invalid boundary definition")?;
                if def.heads.len() != 1 || def.family.is_some() {
                    return Err("expected a single boundary observable".into());
                }
                if let DefinitionBody::Expression(ref expr) = def.body {
                    elab.module.exprs[d.body] = Expr::Written(expr.term.clone());
                }
                defs.push((id, d.name.clone(), def.body));
            }
            Item::Expand(_) => {
                expansions.push((id, ast_stmt::expansion(s).ok_or("invalid pCUT expansion")?))
            }
            Item::Compare(_) => comparisons.push((
                id,
                elab.compare_decl(&ast_stmt::comparison(s).ok_or("invalid ED comparison")?, id)?,
            )),
            Item::Estimate(_) => (),
            _ => return Err("unsupported declaration in a double cylinder expansion".into()),
        }
    }
    let [
        (base, h0, DefinitionBody::Expression(cyl)),
        (full, h, DefinitionBody::Expression(fields)),
        (density_id, density, DefinitionBody::Expression(energy)),
        (dispersion_id, dispersion, DefinitionBody::Dispersion { of }),
        (gap_id, gap, DefinitionBody::Expression(point)),
    ] = defs.as_slice()
    else {
        return Err("expected cylinder, boundary fields, density, one-particle dispersion and gap definitions".into());
    };
    let [g, j] =
        application(&cyl.term, CYLINDER).ok_or("expected doubleCylinder(group, bulk gap)")?
    else {
        return Err("doubleCylinder takes a group and an integer gap".into());
    };
    let group = FinGroup::named(&g.spelled()).ok_or("unknown finite group")?;
    let j = j
        .integer()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or("positive integer bulk gap required")?;
    let [source, k, a, b] = application(&fields.term, "boundaryFields")
        .ok_or("expected boundaryFields(base, subgroup, x, κ)")?
    else {
        return Err("boundaryFields needs four arguments".into());
    };
    let x = SmolStr::new(a.name().ok_or("missing boundary coupling")?);
    let kappa = SmolStr::new(b.name().ok_or("missing bulk coupling")?);
    if x == kappa
        || params.len() != 2
        || !params.contains(&x)
        || !params.contains(&kappa)
        || source.spelled() != h0.as_str()
    {
        return Err(
            "boundaryFields requires the cylinder and two declared small parameters".into(),
        );
    }
    if group.order > 32 {
        return Err("cylinder basis supports groups of order at most 32".into());
    }
    let subgroup = if matches!(k,Term::Set(elements) if matches!(elements.as_slice(),[v] if v.integer()==Some(1)))
    {
        vec![0]
    } else {
        let order = FinGroup::named(&k.spelled())
            .filter(|s| (0..s.order).any(|a| s.element_order(a) == s.order))
            .ok_or("expected a cyclic subgroup or {1}")?
            .order;
        let mut choices = group.subgroup_classes().into_iter().filter(|v| {
            v.len() == order as usize && v.iter().any(|&a| group.element_order(a) == order)
        });
        let selected = choices.next().ok_or("no such cyclic subgroup")?;
        if choices.next().is_some() {
            return Err("ambiguous subgroup conjugacy class".into());
        }
        selected
    };
    let q = group.order as usize / subgroup.len();
    if j == 1 && !group.is_normal_subgroup(&subgroup) {
        return Err("a non-normal boundary at J=1 can mix resonant flux and colour excitations; increase J > 1 or restrict to a normal subgroup boundary".into());
    }
    let [(id, exp)] = expansions.as_slice() else {
        return Err("expected one pCUT expansion".into());
    };
    if exp.method != ast_stmt::ExpansionMethod::Pcut
        || exp.target.as_ref().map(SyntaxNode::trimmed_text).as_deref() != Some(h.as_str())
        || exp.around.as_ref().map(SyntaxNode::trimmed_text).as_deref() != Some(h0.as_str())
        || exp.sector.is_some()
        || exp.start_order.is_some()
    {
        return Err(
            "expected pCUT of the perturbed cylinder around its projector Hamiltonian".into(),
        );
    }
    let [pure, total] = exp.specs.as_slice() else {
        return Err("provide pure and total truncations".into());
    };
    let (
        Truncation::Remainder {
            variable,
            order: Some(r),
        },
        Truncation::Total {
            variables,
            order: Some(n),
        },
    ) = (&pure.truncation, &total.truncation)
    else {
        return Err("expected a remainder and a total order".into());
    };
    if !matches!(q, 2..=6)
        || j > i32::MAX as u32 / 16
        || !(3..=if q > 3 { 9 } else { 11 }).contains(r)
        || !(1..=6).contains(n)
        || variable != &x
        || variables != &[x.clone(), kappa.clone()]
        || !matches!(pure.point.as_deref(),Some([p]) if p.names==[kappa.clone()] && p.value.numerator=="0" && p.value.denominator.is_none())
        || total.point.is_some()
    {
        return Err("expected a supported Potts order at zero bulk coupling and total order 1–6 in the declared coupling pair".into());
    }
    let effective = exp.name.clone();
    if of != &effective
        || !matches!(application(&energy.term,"boundaryDensity"),Some([v]) if v.spelled()==effective.as_str())
        || !matches!(application(&point.term,dispersion),Some([v]) if v.integer()==Some(0))
    {
        return Err(
            "density and gap must refer to this expansion and its zero-momentum band".into(),
        );
    }
    for (_, item) in elab.module.items.iter() {
        if let Item::Estimate(est) = item
            && (est.source != *gap
                || est.var != x
                || !est.at.is_empty()
                || weyl_types::prelude::dlog_outputs(&est.targets).is_none())
        {
            return Err("expected a dlog-Padé estimate from the pure gap".into());
        }
    }
    let series = Typed::new(
        Ty::Series {
            base: ScalarTy::Real,
            vars: VarSet::new(vec![x.clone(), kappa.clone()]),
            val: Valuation::constant(),
        },
        Err::perturbative(Trunc::total_trunc(&[&x, &kappa], n + 1)),
    );
    for (id, name) in [
        (density_id, density),
        (dispersion_id, dispersion),
        (gap_id, gap),
    ] {
        elab.module
            .types
            .set_item(*id, name.clone(), series.clone());
    }
    let mut compare = None;
    for (idx, cmp) in comparisons {
        if compare.is_some() || cmp.target != effective || cmp.order.is_some_and(|o| o != *n) {
            return Err(
                "compare the effective Hamiltonian through the declared total order".into(),
            );
        }
        let Reference::ExactDiagonalization(ref ed) = cmp.reference else {
            return Err("expected cylinder ED".into());
        };
        let [(_, l), (_, 1)] = ed.sizes.as_slice() else {
            return Err("expected circumference and height 1".into());
        };
        if !(2..=3).contains(l)
            || !ed.at.is_empty()
            || !ed.sectors.is_empty()
            || group.order > 6
            || j > 8
            || ed.precision == Some(ast_stmt::Arithmetic::F64)
        {
            return Err("raw double-double ED supports L=2,3 and W=1, |G|≤6, J≤8".into());
        }
        compare = Some(*l);
        elab.module.items[idx] = Item::Compare(cmp);
    }
    let mut reference = |id, name: &SmolStr| {
        elab.module.exprs.alloc(Expr::Ref {
            item: Some(id),
            name: name.clone(),
            indices: SmallVec::new(),
        })
    };
    elab.module.items[*id] = Item::Expand(ExpandDecl {
        start_order: None,
        name: effective.clone(),
        method: ExpansionMethod::Pcut,
        target: reference(*full, h),
        around: reference(*base, h0),
        primary_trunc: Trunc::box_trunc(&[(&x, *r)]),
        alt_trunc: Some(Trunc::total_trunc(&[&x, &kappa], n + 1)),
        zeroed: vec![kappa.clone()],
        point: vec![],
        integers: BTreeMap::new(),
        sector: None,
    });
    Ok(DoubleBoundary {
        group,
        subgroup,
        j,
        x,
        kappa,
        effective,
        density: density.clone(),
        dispersion: dispersion.clone(),
        gap: gap.clone(),
        pure: r - 1,
        total: *n,
        compare,
    })
}
