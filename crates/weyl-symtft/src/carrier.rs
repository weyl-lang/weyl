//! The `fusion` carrier: exact evaluation of terms of a theory backed by a fusion category.

use smol_str::SmolStr;
use weyl_core::{
    Carrier, CarrierEval, Coeff, CoreModule, CoreTerm, CoreTheory, GenAlgebra,
    MonoidalLinearCarrier, Obj, TypeEnv, check_term,
};
use weyl_num::Cyclotomic;
use weyl_topo::FusionData;
use weyl_types::FusionCat;

use crate::diagram;
use crate::mpo::{self, carrier_of};

/// The normalizers this crate adds to those of `weyl-core`.
pub const CARRIERS: &[&(dyn CarrierEval + Sync)] = &[&FusionCarrier];

/// `normalize(fusion)`: linear combinations of closed MPO loops are multiplied out by the
/// fusion rules, and string diagrams are evaluated with the exact `F` and `R` symbols.
#[derive(Debug, Default, Clone, Copy)]
pub struct FusionCarrier;

impl FusionCarrier {
    /// Decide `lhs = rhs`, or `None` if the terms are not closed loops or diagrams of one
    /// category.
    pub fn try_decide_equal(theory: &CoreTheory, lhs: &CoreTerm, rhs: &CoreTerm) -> Option<bool> {
        if let Some(equal) = mpo::try_decide_equal(theory, lhs, rhs) {
            return Some(equal);
        }
        let Some(Carrier::Fusion(category)) = &theory.carrier else {
            return None;
        };
        let cached = carrier_of(category).ok()?;
        let lhs = diagram::eval(theory, lhs, &cached.data, 0)?;
        let rhs = diagram::eval(theory, rhs, &cached.data, 0)?;
        Some(lhs == rhs)
    }
}

/// The generator of `theory` that is the loop `O_a` of `category`.
fn loop_term(theory: &CoreTheory, category: &FusionCat, a: usize, on: &Obj) -> Option<CoreTerm> {
    if a == 0 {
        return Some(CoreTerm::Id(on.clone()));
    }
    theory.generators.iter().find_map(|(name, decl)| {
        let GenAlgebra::MpoLoop {
            category: of,
            simple_index,
        } = decl.algebra.as_ref()?
        else {
            return None;
        };
        (of == category && *simple_index == a).then(|| CoreTerm::generator(name.clone(), vec![]))
    })
}

fn gaussian(x: &Cyclotomic) -> Option<Coeff> {
    let half = weyl_num::Rational::new_i64(1, 2).ok()?;
    let re = (x + &x.conj()).scale(&half);
    let mut im = Cyclotomic::zero(x.order());
    if &re != x {
        if !x.order().is_multiple_of(4) {
            return None;
        }
        let minus_i = Cyclotomic::root(x.order(), -i64::from(x.order() / 4));
        im = &(x + &(-&re)) * &minus_i;
    }
    Some(Coeff::CRat(weyl_canonical::CRational::new(
        re.as_rational()?,
        im.as_rational()?,
    )))
}

/// Express an evaluated diagram as a multiple of an identity or of a declared generator.
fn diagram_term(
    theory: &CoreTheory,
    data: &FusionData,
    term: &CoreTerm,
    (dom, cod): (&Obj, &Obj),
) -> Result<CoreTerm, String> {
    let value = diagram::eval(theory, term, data, 0)
        .ok_or("the term is not a string diagram of the theory's fusion category")?;
    if value.blocks.is_empty() {
        return Ok(CoreTerm::Zero {
            dom: dom.clone(),
            cod: cod.clone(),
        });
    }
    let identity = (dom == cod).then(|| CoreTerm::Id(dom.clone()));
    let declared = theory.generators.iter().filter(|(_, decl)| {
        decl.index_params.is_empty()
            && decl.dom.normalize_monoidal() == *dom
            && decl.cod.normalize_monoidal() == *cod
    });
    let candidates = identity
        .into_iter()
        .chain(declared.map(|(name, _)| CoreTerm::generator(name.clone(), vec![])));
    for candidate in candidates {
        let Some(basis) = diagram::eval(theory, &candidate, data, 0) else {
            continue;
        };
        let pivot = basis.blocks.iter().find_map(|(charge, block)| {
            let (row, col, entry) = block.iter().enumerate().find_map(|(r, row)| {
                let (c, x) = row.iter().enumerate().find(|(_, x)| !x.is_zero())?;
                Some((r, c, x))
            })?;
            Some((*charge, row, col, entry.inv()?))
        });
        let Some((charge, row, col, inverse)) = pivot else {
            continue;
        };
        let Some(entry) = value.blocks.get(&charge).map(|b| &b[row][col]) else {
            continue;
        };
        let Some(ratio) = gaussian(&(entry * &inverse)) else {
            continue;
        };
        let scaled = CoreTerm::scale(ratio, candidate);
        if diagram::eval(theory, &scaled, data, 0).as_ref() == Some(&value) {
            return MonoidalLinearCarrier.normalize(theory, &scaled);
        }
    }
    Err(
        "the diagram is not a Gaussian-rational multiple of an identity or a declared generator"
            .into(),
    )
}

impl CarrierEval for FusionCarrier {
    fn carrier_name(&self) -> &'static str {
        "fusion"
    }

    fn normalize(&self, theory: &CoreTheory, term: &CoreTerm) -> Result<CoreTerm, String> {
        let typed = check_term(theory, &TypeEnv::default(), term).map_err(|e| e.message)?;
        let Obj::Hom(dom, cod) = typed.ty.normalize_monoidal() else {
            return Err("only morphisms have a normal form in a fusion category".into());
        };
        if let Some(category) = mpo::category_of(theory, term) {
            let cached = carrier_of(&category)?;
            if let Some(sum) = mpo::loop_combination(theory, term, &category, &cached.data, 0) {
                let zero = CoreTerm::Zero {
                    dom: (*dom).clone(),
                    cod: (*cod).clone(),
                };
                let sum = sum.into_iter().try_fold(zero, |acc, (c, a)| {
                    let op = loop_term(theory, &category, a, &dom).ok_or_else(|| {
                        format!(
                            "the product contains the loop of `{}` in {category}, which `{}` does not declare",
                            cached.data.names[a], theory.name
                        )
                    })?;
                    Ok::<_, String>(CoreTerm::plus(acc, CoreTerm::scale(c, op)))
                })?;
                return MonoidalLinearCarrier.normalize(theory, &sum);
            }
        }
        let Some(Carrier::Fusion(category)) = &theory.carrier else {
            return Err(format!(
                "`{}` declares no fusion category (`carrier fusion(C)`) and the term is not made of closed MPO loops",
                theory.name
            ));
        };
        diagram_term(theory, &carrier_of(category)?.data, term, (&dom, &cod))
    }

    fn check_equal(
        &self,
        theory: &CoreTheory,
        lhs: &CoreTerm,
        rhs: &CoreTerm,
    ) -> Result<bool, String> {
        Self::try_decide_equal(theory, lhs, rhs).ok_or_else(|| {
            "the terms are not closed loops or diagrams of one fusion category".into()
        })
    }
}

/// The Core equivalence prover the compiler injects: exact evaluation in the theory's fusion
/// category where it decides, equality saturation from `fallback` otherwise.
pub fn prove_exact_equiv(
    theory: &CoreTheory,
    params: &[(SmolStr, Obj)],
    lhs: &CoreTerm,
    rhs: &CoreTerm,
    fallback: impl Fn(&CoreTheory, &[(SmolStr, Obj)], &CoreTerm, &CoreTerm) -> bool,
) -> bool {
    params
        .is_empty()
        .then(|| FusionCarrier::try_decide_equal(theory, lhs, rhs))
        .flatten()
        .unwrap_or_else(|| fallback(theory, params, lhs, rhs))
}

/// Check the closed exact equations that admit numeric evaluation. Parameterized
/// and symbolic equations remain presentation hypotheses, with no numerical verdict.
pub fn verify_fusion_theories(module: &CoreModule) -> Vec<String> {
    let mut errors = Vec::new();
    for theory in module.theories.values() {
        let Some(Carrier::Fusion(kind)) = &theory.carrier else {
            continue;
        };
        let mut closed = theory.closed_laws().peekable();
        if closed.peek().is_none() {
            continue;
        }
        if let Err(msg) = carrier_of(kind) {
            errors.push(format!(
                "theory `{}`: fusion/MPO carrier verification failed: {msg}",
                theory.name
            ));
            continue;
        }
        for (label, _, lhs, rhs) in closed {
            let expand =
                |term| weyl_core::check::expand_defs_in_term(theory, term, &Default::default(), 0);
            let (lhs, rhs) = (expand(lhs), expand(rhs));
            let issue = match FusionCarrier::try_decide_equal(theory, &lhs, &rhs) {
                Some(true) => continue,
                Some(false) => "refuted by",
                None if lhs
                    .coefficients()
                    .chain(rhs.coefficients())
                    .any(|k| !matches!(k, Coeff::CRat(_))) =>
                {
                    continue;
                }
                None => "could not be verified in",
            };
            errors.push(format!(
                "theory `{}`: exact law `{label}` {issue} exact fusion/MPO carrier {kind}",
                theory.name
            ));
        }
    }
    errors
}
