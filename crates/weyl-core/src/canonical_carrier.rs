//! Unified canonical operator-algebra carrier connecting `weyl-canonical` (exact Pauli,
//! Majorana, and CAR fermion algebras) directly into Core Weyl's `CarrierEval` interface.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_canonical::{
    CRational, FermiWord, MajoranaWord, Monomial, PauliAxis, PauliWord, Phase, Tensor,
};

use crate::check::{beta_reduce, subst_index};
use crate::eval::{CarrierEval, MonoidalLinearCarrier};
use crate::ir::{Coeff, CoreTerm, CoreTheory, GenAlgebra, IndexArg, Obj};

/// Authoritative Pauli / Majorana / CAR + monoidal-linear normalizer backed by `weyl-canonical`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CanonicalAlgebraCarrier;

type CanonicalWord = Tensor<PauliWord, Tensor<MajoranaWord, FermiWord>>;
type CanonicalPoly = BTreeMap<CanonicalWord, Vec<Coeff>>;
type FastPauliPoly = BTreeMap<PauliWord, CRational>;

#[derive(Default)]
struct ModeTable {
    keys: BTreeMap<(SmolStr, Vec<IndexArg>), u32>,
    entries: Vec<(SmolStr, Vec<IndexArg>)>,
}
impl ModeTable {
    fn intern(&mut self, family: SmolStr, args: Vec<IndexArg>) -> u32 {
        *self.keys.entry((family, args)).or_insert_with_key(|key| {
            let id = self.entries.len() as u32;
            self.entries.push(key.clone());
            id
        })
    }
    fn resolve(&self, id: u32) -> &(SmolStr, Vec<IndexArg>) {
        &self.entries[id as usize]
    }
}

#[derive(Default)]
struct ModeInterner {
    pauli: ModeTable,
    majorana: ModeTable,
    fermi: ModeTable,
}

#[derive(Clone)]
struct CarrierBinding {
    obj: Obj,
    pauli_names: BTreeMap<(SmolStr, usize), [Option<SmolStr>; 3]>,
    majorana_names: BTreeMap<(SmolStr, usize), SmolStr>,
    fermi_names: BTreeMap<(SmolStr, usize), (Option<SmolStr>, Option<SmolStr>)>,
}

impl CarrierBinding {
    fn from_theory(theory: &CoreTheory, obj: &Obj) -> Self {
        let norm_obj = obj.normalize_monoidal();
        let mut pauli_names: BTreeMap<(SmolStr, usize), [Option<SmolStr>; 3]> = BTreeMap::new();
        let mut majorana_names: BTreeMap<(SmolStr, usize), SmolStr> = BTreeMap::new();
        let mut fermi_names: BTreeMap<(SmolStr, usize), (Option<SmolStr>, Option<SmolStr>)> =
            BTreeMap::new();

        for (gname, decl) in &theory.generators {
            if decl.dom.normalize_monoidal() != norm_obj
                || decl.cod.normalize_monoidal() != norm_obj
            {
                continue;
            }
            let arity = decl.index_params.len();
            if let Some(alg) = &decl.algebra {
                match alg {
                    GenAlgebra::Pauli { family, axis } => {
                        let entry = pauli_names
                            .entry((family.clone(), arity))
                            .or_insert([None, None, None]);
                        let slot = axis_slot(*axis);
                        if entry[slot].is_none() {
                            entry[slot] = Some(gname.clone());
                        }
                    }
                    GenAlgebra::Majorana { family } => {
                        majorana_names
                            .entry((family.clone(), arity))
                            .or_insert_with(|| gname.clone());
                    }
                    GenAlgebra::Fermion { family, dagger } => {
                        let entry = fermi_names
                            .entry((family.clone(), arity))
                            .or_insert((None, None));
                        if *dagger {
                            if entry.1.is_none() {
                                entry.1 = Some(gname.clone());
                            }
                        } else if entry.0.is_none() {
                            entry.0 = Some(gname.clone());
                        }
                    }
                    GenAlgebra::MpoLoop { .. } => {}
                }
            }
        }

        Self {
            obj: norm_obj,
            pauli_names,
            majorana_names,
            fermi_names,
        }
    }
}

fn axis_slot(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

fn resolve_canonical_gen(
    theory: &CoreTheory,
    name: &str,
    indices: &[IndexArg],
) -> Option<(GenAlgebra, Obj)> {
    let decl = theory.generators.get(name)?;
    let dom = decl.dom.normalize_monoidal();
    if dom != decl.cod.normalize_monoidal() || decl.index_params.len() != indices.len() {
        return None;
    }
    match &decl.algebra {
        Some(GenAlgebra::MpoLoop { .. }) | None => None,
        Some(algebra) => Some((algebra.clone(), dom)),
    }
}

fn mul_phase_crat(phase: Phase, c: &CRational) -> CRational {
    match phase {
        Phase::One => c.clone(),
        Phase::MinusOne => -c,
        Phase::I => CRational::new(-c.im.clone(), c.re.clone()),
        Phase::MinusI => CRational::new(c.im.clone(), -c.re.clone()),
    }
}

fn fast_pauli_add_term(out: &mut FastPauliPoly, word: PauliWord, coeff: CRational) {
    if coeff.is_zero() {
        return;
    }
    use std::collections::btree_map::Entry;
    match out.entry(word) {
        Entry::Vacant(v) => {
            v.insert(coeff);
        }
        Entry::Occupied(mut o) => {
            let sum = o.get() + &coeff;
            if sum.is_zero() {
                o.remove();
            } else {
                o.insert(sum);
            }
        }
    }
}

fn fast_pauli_add(a: &mut FastPauliPoly, b: FastPauliPoly) {
    for (w, c) in b {
        fast_pauli_add_term(a, w, c);
    }
}

fn fast_pauli_scale(a: &FastPauliPoly, factor: &CRational) -> FastPauliPoly {
    if factor.is_zero() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (w, c) in a {
        let prod = c * factor;
        if !prod.is_zero() {
            out.insert(w.clone(), prod);
        }
    }
    out
}

fn fast_pauli_mul(a: &FastPauliPoly, b: &FastPauliPoly) -> FastPauliPoly {
    let mut out = BTreeMap::new();
    for (wa, ca) in a {
        for (wb, cb) in b {
            let (phase, word) = wa.mul_word(wb);
            let prod = mul_phase_crat(phase, &(ca * cb));
            fast_pauli_add_term(&mut out, word, prod);
        }
    }
    out
}

fn fast_pauli_adj(a: &FastPauliPoly) -> FastPauliPoly {
    a.iter().map(|(w, c)| (w.clone(), c.conj())).collect()
}

fn poly_add_term(out: &mut CanonicalPoly, word: CanonicalWord, coeff: Coeff) {
    if coeff.is_zero() {
        return;
    }
    let list = out.entry(word.clone()).or_default();
    for existing in list.iter_mut() {
        if let Some(sum) = existing.try_add(&coeff) {
            *existing = sum;
            list.retain(|c| !c.is_zero());
            if list.is_empty() {
                out.remove(&word);
            } else {
                list.sort();
            }
            return;
        }
    }
    list.push(coeff);
    list.sort();
}

fn poly_add(a: &mut CanonicalPoly, b: CanonicalPoly) {
    for (word, coeffs) in b {
        for coeff in coeffs {
            poly_add_term(a, word.clone(), coeff);
        }
    }
}

fn poly_scale(poly: &CanonicalPoly, factor: &Coeff) -> CanonicalPoly {
    if factor.is_zero() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (w, coeffs) in poly {
        for c in coeffs {
            poly_add_term(&mut out, w.clone(), c.mul(factor));
        }
    }
    out
}

fn poly_mul(a: &CanonicalPoly, b: &CanonicalPoly) -> CanonicalPoly {
    let mut out = BTreeMap::new();
    let mut buf: Vec<(CanonicalWord, CRational)> = Vec::new();
    for (wa, cas) in a {
        for (wb, cbs) in b {
            buf.clear();
            wa.mul_into(wb, &mut buf);
            for (word, phase) in &buf {
                let phase_coeff = Coeff::CRat(phase.clone());
                for ca in cas {
                    for cb in cbs {
                        let prod = ca.mul(cb).mul(&phase_coeff);
                        poly_add_term(&mut out, word.clone(), prod);
                    }
                }
            }
        }
    }
    out
}

fn poly_adj(a: &CanonicalPoly) -> CanonicalPoly {
    let mut out = BTreeMap::new();
    let mut buf: Vec<(CanonicalWord, CRational)> = Vec::new();
    for (w, coeffs) in a {
        buf.clear();
        w.adjoint_into(&mut buf);
        for (adj_w, phase) in &buf {
            let phase_coeff = Coeff::CRat(phase.clone());
            for c in coeffs {
                poly_add_term(&mut out, adj_w.clone(), c.conj().mul(&phase_coeff));
            }
        }
    }
    out
}

fn merge_obj(a: Option<Obj>, b: Option<Obj>) -> Result<Option<Obj>, ()> {
    match (a, b) {
        (None, x) | (x, None) => Ok(x),
        (Some(oa), Some(ob)) if oa == ob => Ok(Some(oa)),
        _ => Err(()),
    }
}

// The Pauli specialization stores a single Gaussian coefficient per word.
// Object checks, local definitions and index binding are identical for both
// representations and must not depend on which backend succeeds first.
trait Polynomial: Default + Clone + Eq {
    fn one() -> Self;
    fn generator(
        alg: GenAlgebra,
        indices: &[IndexArg],
        modes: &mut ModeInterner,
    ) -> Result<Self, ()>;
    fn scaled(&self, coeff: &Coeff) -> Result<Self, ()>;
    fn add(&mut self, rhs: Self);
    fn mul(&self, rhs: &Self) -> Self;
    fn adj(&self) -> Self;
    fn terms(self) -> impl Iterator<Item = (CanonicalWord, Vec<Coeff>)>;
}

impl Polynomial for FastPauliPoly {
    fn one() -> Self {
        BTreeMap::from([(PauliWord::identity(), CRational::one())])
    }
    fn generator(
        alg: GenAlgebra,
        indices: &[IndexArg],
        modes: &mut ModeInterner,
    ) -> Result<Self, ()> {
        let GenAlgebra::Pauli { family, axis } = alg else {
            return Err(());
        };
        let id = modes.pauli.intern(family, indices.to_vec());
        Ok(BTreeMap::from([(
            PauliWord::single(id, axis),
            CRational::one(),
        )]))
    }
    fn scaled(&self, coeff: &Coeff) -> Result<Self, ()> {
        let Coeff::CRat(q) = coeff else {
            return Err(());
        };
        Ok(fast_pauli_scale(self, q))
    }
    fn add(&mut self, rhs: Self) {
        fast_pauli_add(self, rhs)
    }
    fn mul(&self, rhs: &Self) -> Self {
        fast_pauli_mul(self, rhs)
    }
    fn adj(&self) -> Self {
        fast_pauli_adj(self)
    }
    fn terms(self) -> impl Iterator<Item = (CanonicalWord, Vec<Coeff>)> {
        self.into_iter().map(|(w, q)| {
            (
                Tensor(w, Tensor(MajoranaWord::identity(), FermiWord::identity())),
                vec![Coeff::CRat(q)],
            )
        })
    }
}

impl Polynomial for CanonicalPoly {
    fn one() -> Self {
        BTreeMap::from([(CanonicalWord::identity(), vec![Coeff::one()])])
    }
    fn generator(
        alg: GenAlgebra,
        indices: &[IndexArg],
        modes: &mut ModeInterner,
    ) -> Result<Self, ()> {
        let mut word = CanonicalWord::identity();
        let Tensor(pauli, Tensor(majorana, fermion)) = &mut word;
        match alg {
            GenAlgebra::Pauli { family, axis } => {
                *pauli = PauliWord::single(modes.pauli.intern(family, indices.to_vec()), axis)
            }
            GenAlgebra::Majorana { family } => {
                *majorana = MajoranaWord::single(modes.majorana.intern(family, indices.to_vec()))
            }
            GenAlgebra::Fermion { family, dagger } => {
                let id = modes.fermi.intern(family, indices.to_vec());
                *fermion = if dagger {
                    FermiWord::create(id)
                } else {
                    FermiWord::annihilate(id)
                };
            }
            GenAlgebra::MpoLoop { .. } => return Err(()),
        }
        Ok(BTreeMap::from([(word, vec![Coeff::one()])]))
    }
    fn scaled(&self, coeff: &Coeff) -> Result<Self, ()> {
        Ok(poly_scale(self, coeff))
    }
    fn add(&mut self, rhs: Self) {
        poly_add(self, rhs)
    }
    fn mul(&self, rhs: &Self) -> Self {
        poly_mul(self, rhs)
    }
    fn adj(&self) -> Self {
        poly_adj(self)
    }
    fn terms(self) -> impl Iterator<Item = (CanonicalWord, Vec<Coeff>)> {
        self.into_iter()
    }
}

/// A polynomial carries its endomorphism space and whether any operator
/// generator was used. Pure structural equations stay in the diagram carrier.
#[derive(Clone)]
struct Value<P> {
    poly: P,
    space: Option<Obj>,
    operator: bool,
}

impl<P: Polynomial> Value<P> {
    fn combine(&mut self, rhs: Self, add: bool) -> Result<(), ()> {
        self.space = merge_obj(self.space.take(), rhs.space)?;
        self.operator |= rhs.operator;
        if add {
            self.poly.add(rhs.poly)
        } else {
            self.poly = self.poly.mul(&rhs.poly)
        }
        Ok(())
    }
}

#[derive(Default)]
struct Evaluator<P> {
    modes: ModeInterner,
    visiting: BTreeSet<SmolStr>,
    cache: BTreeMap<SmolStr, Value<P>>,
}

impl<P: Polynomial> Evaluator<P> {
    fn eval(&mut self, theory: &CoreTheory, term: &CoreTerm) -> Result<Value<P>, ()> {
        use CoreTerm::*;
        match term {
            Var(name) => {
                if let Some(hit) = self.cache.get(name) {
                    return Ok(hit.clone());
                }
                let Some(def) = theory.defs.get(name) else {
                    return self.eval(theory, &CoreTerm::generator(name.clone(), vec![]));
                };
                if !self.visiting.insert(name.clone()) {
                    return Err(());
                }
                let res = self.eval(theory, def);
                self.visiting.remove(name);
                let value = res?;
                self.cache.insert(name.clone(), value.clone());
                Ok(value)
            }
            Id(obj) => Ok(Value {
                poly: P::one(),
                space: Some(obj.normalize_monoidal()),
                operator: false,
            }),
            Zero { dom, cod } => {
                let space = dom.normalize_monoidal();
                if space != cod.normalize_monoidal() {
                    return Err(());
                }
                Ok(Value {
                    poly: P::default(),
                    space: Some(space),
                    operator: false,
                })
            }
            Gen { name, indices } => {
                let (alg, obj) = resolve_canonical_gen(theory, name, indices).ok_or(())?;
                Ok(Value {
                    poly: P::generator(alg, indices, &mut self.modes)?,
                    space: Some(obj),
                    operator: true,
                })
            }
            Scale { coeff, body } => {
                let mut value = self.eval(theory, body)?;
                value.poly = value.poly.scaled(coeff)?;
                Ok(value)
            }
            Adj(body) => {
                let mut value = self.eval(theory, body)?;
                value.poly = value.poly.adj();
                Ok(value)
            }
            Comp(a, b) | Add(a, b) => {
                let mut value = self.eval(theory, a)?;
                value.combine(self.eval(theory, b)?, matches!(term, Add(..)))?;
                Ok(value)
            }
            Sum {
                binder,
                domain,
                body,
            }
            | Prod {
                binder,
                domain,
                body,
            } => {
                let add = matches!(term, Sum { .. });
                let mut value = Value {
                    poly: if add { P::default() } else { P::one() },
                    space: None,
                    operator: false,
                };
                for el in domain.small_elements().ok_or(())? {
                    let inst = subst_index(body, binder, &el);
                    value.combine(self.eval(theory, &inst)?, add)?;
                }
                Ok(value)
            }
            _ => Err(()),
        }
    }

    fn equal(theory: &CoreTheory, lhs: &CoreTerm, rhs: &CoreTerm) -> Option<bool> {
        let mut eval = Self::default();
        let l = eval.eval(theory, lhs).ok()?;
        let r = eval.eval(theory, rhs).ok()?;
        if !(l.operator || r.operator) {
            return None;
        }
        merge_obj(l.space, r.space).ok()?;
        Some(l.poly == r.poly)
    }

    fn normalize(theory: &CoreTheory, term: &CoreTerm) -> Option<CoreTerm> {
        let mut eval = Self::default();
        let Value {
            poly,
            space: Some(obj),
            operator: true,
        } = eval.eval(theory, term).ok()?
        else {
            return None;
        };
        let binding = CarrierBinding::from_theory(theory, &obj);
        canonical_poly_to_term(poly.terms(), &eval.modes, &binding).ok()
    }
}

fn canonical_poly_to_term(
    poly: impl Iterator<Item = (CanonicalWord, Vec<Coeff>)>,
    modes: &ModeInterner,
    binding: &CarrierBinding,
) -> Result<CoreTerm, ()> {
    let mut terms = Vec::with_capacity(poly.size_hint().0);
    for (Tensor(pw, Tensor(mw, fw)), coeffs) in poly {
        let mut factors = Vec::new();
        for (id, axis) in pw.entries() {
            let (family, args) = modes.pauli.resolve(id);
            let names = binding
                .pauli_names
                .get(&(family.clone(), args.len()))
                .ok_or(())?;
            let gname = names[axis_slot(axis)].as_ref().ok_or(())?;
            factors.push(CoreTerm::generator(gname.clone(), args.clone()));
        }
        for id in mw.indices() {
            let (family, args) = modes.majorana.resolve(id);
            let gname = binding
                .majorana_names
                .get(&(family.clone(), args.len()))
                .ok_or(())?;
            factors.push(CoreTerm::generator(gname.clone(), args.clone()));
        }
        for &id in fw.creators() {
            let (family, args) = modes.fermi.resolve(id);
            let (_, dag) = binding
                .fermi_names
                .get(&(family.clone(), args.len()))
                .ok_or(())?;
            let gname = dag.as_ref().ok_or(())?;
            factors.push(CoreTerm::generator(gname.clone(), args.clone()));
        }
        for &id in fw.annihilators() {
            let (family, args) = modes.fermi.resolve(id);
            let (ann, _) = binding
                .fermi_names
                .get(&(family.clone(), args.len()))
                .ok_or(())?;
            let gname = ann.as_ref().ok_or(())?;
            factors.push(CoreTerm::generator(gname.clone(), args.clone()));
        }
        let mut iter = factors.into_iter();
        let base = match iter.next() {
            None => CoreTerm::Id(binding.obj.clone()),
            Some(first) => iter.fold(first, CoreTerm::comp),
        };
        for coeff in coeffs {
            let scaled = if coeff.is_one() {
                base.clone()
            } else {
                CoreTerm::scale(coeff, base.clone())
            };
            terms.push(scaled);
        }
    }
    if terms.is_empty() {
        return Ok(CoreTerm::Zero {
            dom: binding.obj.clone(),
            cod: binding.obj.clone(),
        });
    }
    let mut it = terms.into_iter();
    let first = it.next().unwrap();
    Ok(it.fold(first, CoreTerm::plus))
}

impl CanonicalAlgebraCarrier {
    /// Decide exact equality `lhs == rhs` directly inside the canonical Pauli/Majorana/CAR
    /// algebra without distributing intermediate products.
    pub fn try_decide_equal(theory: &CoreTheory, lhs: &CoreTerm, rhs: &CoreTerm) -> Option<bool> {
        let lhs_red = beta_reduce(lhs, 1024).ok()?;
        let rhs_red = beta_reduce(rhs, 1024).ok()?;
        let equal = Evaluator::<FastPauliPoly>::equal(theory, &lhs_red, &rhs_red)
            .or_else(|| Evaluator::<CanonicalPoly>::equal(theory, &lhs_red, &rhs_red))?;
        // A presentation may impose additional identifications.
        (equal || theory.exact_laws().next().is_none()).then_some(equal)
    }
}

impl CarrierEval for CanonicalAlgebraCarrier {
    fn carrier_name(&self) -> &'static str {
        "canonical"
    }

    fn normalize(&self, theory: &CoreTheory, term: &CoreTerm) -> Result<CoreTerm, String> {
        let reduced = beta_reduce(term, 1024).map_err(|e| e.message)?;
        Evaluator::<FastPauliPoly>::normalize(theory, &reduced)
            .or_else(|| Evaluator::<CanonicalPoly>::normalize(theory, &reduced))
            .map_or_else(|| MonoidalLinearCarrier.normalize(theory, &reduced), Ok)
    }

    fn check_equal(
        &self,
        theory: &CoreTheory,
        lhs: &CoreTerm,
        rhs: &CoreTerm,
    ) -> Result<bool, String> {
        if let Some(verdict) = Self::try_decide_equal(theory, lhs, rhs) {
            return Ok(verdict);
        }
        Ok(self.normalize(theory, lhs)? == self.normalize(theory, rhs)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::GenDecl;

    fn pauli(name: &str, axis: PauliAxis, params: &[&str], on: &Obj) -> GenDecl {
        let params = params.iter().map(|p| ((*p).into(), "Index".into()));
        GenDecl::in_algebra(
            name,
            params.collect(),
            on.clone(),
            GenAlgebra::Pauli {
                family: "σ".into(),
                axis,
            },
        )
    }

    fn pauli_theory() -> CoreTheory {
        let q = Obj::named("Q");
        let mut theory = CoreTheory {
            name: SmolStr::new("SpinChain"),
            objects: vec![SmolStr::new("Q")],
            ..Default::default()
        };
        // The names are arbitrary on purpose: only the declared algebra matters.
        for (name, axis) in [
            ("p", PauliAxis::X),
            ("q", PauliAxis::Y),
            ("r", PauliAxis::Z),
        ] {
            theory
                .generators
                .insert(name.into(), pauli(name, axis, &["i"], &q));
        }
        theory
    }

    #[test]
    fn both_polynomial_representations_agree_on_indexed_local_definitions() {
        use crate::ir::IndexDomain;
        let mut theory = pauli_theory();
        let prod = CoreTerm::Prod {
            binder: "i".into(),
            domain: IndexDomain::Range { start: 0, end: 3 },
            body: Box::new(CoreTerm::generator("p", vec![IndexArg::Name("i".into())])),
        };
        theory
            .defs
            .insert("word".into(), CoreTerm::scale(Coeff::imag_unit(), prod));
        let word = CoreTerm::var("word");
        let expr = CoreTerm::comp(CoreTerm::adj(word.clone()), word);
        let identity = CoreTerm::Id(Obj::named("Q"));
        assert_eq!(
            Evaluator::<CanonicalPoly>::normalize(&theory, &expr),
            Some(identity.clone())
        );
        assert_eq!(
            Evaluator::<FastPauliPoly>::normalize(&theory, &expr),
            Some(identity)
        );
    }

    #[test]
    fn symbolic_products_ignore_grouping_and_unit_coefficients() {
        let (x, y, z) = (Coeff::sym("x"), Coeff::sym("y"), Coeff::sym("z"));
        assert_eq!(x.mul(&z).mul(&y), x.mul(&z.mul(&y)));
        assert_eq!(x.neg().neg(), x);
        assert_eq!(x.neg().mul(&Coeff::from_i64(-1)), x);
        assert_eq!(x.mul(&y).try_add(&y.neg().mul(&x)), Some(Coeff::zero()));
    }

    #[test]
    fn canonical_carrier_reduces_pauli_products_preserving_declared_object() {
        let theory = pauli_theory();
        let sx0 = CoreTerm::generator("p", vec![IndexArg::Int(0)]);
        let sy0 = CoreTerm::generator("q", vec![IndexArg::Int(0)]);
        let sz0 = CoreTerm::generator("r", vec![IndexArg::Int(0)]);

        let prod = CoreTerm::comp(sx0.clone(), sy0.clone());
        let nf = CanonicalAlgebraCarrier.normalize(&theory, &prod).unwrap();
        assert_eq!(nf, CoreTerm::scale(Coeff::imag_unit(), sz0.clone()));

        let sq = CoreTerm::comp(sx0.clone(), sx0);
        assert_eq!(
            CanonicalAlgebraCarrier.normalize(&theory, &sq).unwrap(),
            CoreTerm::Id(Obj::named("Q"))
        );
    }

    #[test]
    fn canonical_carrier_never_emits_undeclared_axis_and_preserves_multi_index_arity() {
        let q = Obj::named("Q");
        let mut no_y = CoreTheory {
            name: SmolStr::new("XZOnly"),
            objects: vec![SmolStr::new("Q")],
            ..Default::default()
        };
        for (name, axis) in [("p", PauliAxis::X), ("r", PauliAxis::Z)] {
            no_y.generators
                .insert(name.into(), pauli(name, axis, &["x", "y"], &q));
        }
        let sx01 = CoreTerm::generator("p", vec![IndexArg::Int(0), IndexArg::Int(1)]);
        let sz01 = CoreTerm::generator("r", vec![IndexArg::Int(0), IndexArg::Int(1)]);
        let xz = CoreTerm::comp(sx01.clone(), sz01);
        assert_eq!(CanonicalAlgebraCarrier.normalize(&no_y, &xz).unwrap(), xz);
        let xx = CoreTerm::comp(sx01.clone(), sx01);
        assert_eq!(
            CanonicalAlgebraCarrier.normalize(&no_y, &xx).unwrap(),
            CoreTerm::Id(q)
        );
    }

    #[test]
    fn a_name_that_looks_like_a_pauli_operator_carries_no_algebra() {
        let q = Obj::named("Q");
        let mut theory = CoreTheory {
            name: "Plain".into(),
            objects: vec!["Q".into()],
            ..Default::default()
        };
        theory.generators.insert(
            "sigma_x".into(),
            GenDecl {
                name: "sigma_x".into(),
                index_params: vec![],
                dom: q.clone(),
                cod: q,
                hermitian: true,
                unitary: true,
                algebra: None,
            },
        );
        let x = CoreTerm::generator("sigma_x", vec![]);
        assert_eq!(
            CanonicalAlgebraCarrier::try_decide_equal(
                &theory,
                &x,
                &CoreTerm::comp(x.clone(), x.clone())
            ),
            None
        );
    }
}
