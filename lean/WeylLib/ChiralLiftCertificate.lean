import WeylLib.ChiralTransport
import WeylLib.ChiralRestriction

/-! Finite evidence for a pointed chiral relabeling. The proposed map
on the table and its inverse are supplied separately. The associator
equation is tested on the unique path for each ordered triple. -/
namespace WeylLib.Chiral
open Symbols Entry WeylLib.Topo.DoubleRep CategoryTheory
local infix:50 " ≐ " => Entry.Same

structure PointAction (r : ℕ) where
  product : Fin r → Fin r → Fin r
  image : Fin (r*r) → Fin (r*r)
  preimage : Fin (r*r) → Fin (r*r)
  angle : Fin (r*r) → Fin (r*r) → ℕ

namespace PointAction
variable {r : ℕ} [NeZero r] (P : PointAction r) {p : Polynomial}
    (C : Input p r) (W : Witness p)

abbrev Label (r : ℕ) := Fin r × Fin r

def prod (a b : Label r) : Label r := (P.product a.1 b.1,P.product a.2 b.2)
def src (a : Label r) := Input.pairIndex (P.preimage (finProdFinEquiv a))
def dst (a : Label r) := Input.pairIndex (P.image (finProdFinEquiv a))
def phase (p : Polynomial) (a b : Label r) :=
  power (generator p) (P.angle (finProdFinEquiv a) (finProdFinEquiv b))
def crossing (a b c : Label r) :=
  C.R a.1 b.1 c.1 * Input.rev W a.2 b.2 c.2
def assoc (a b c d i j : Label r) :=
  C.F a.1 b.1 c.1 d.1 i.1 j.1 * C.G a.2 b.2 c.2 d.2 i.2 j.2

abbrev Checks :=
  (∀ a b i, C.N a b i = true ↔ i = P.product a b) ∧
  (∀ i, P.dst (P.src i) = i) ∧ (∀ i, P.src (P.dst i) = i) ∧
  P.src 0 = 0 ∧
  (∀ a b, P.prod (P.src a) (P.src b) = P.src (P.prod a b)) ∧
  (∀ a, P.phase p 0 a ≐ 1) ∧ (∀ a, P.phase p a 0 ≐ 1) ∧
  (∀ a b, P.phase p a b * crossing C W (P.src a) (P.src b) (P.src (P.prod a b)) ≐
    crossing C W a b (P.prod a b) * P.phase p b a)

abbrev Associative (a : Label r) :=
  ∀ b c, let i := P.prod a b
         let j := P.prod b c
         let d := P.prod i c
         P.phase p a b * P.phase p i c *
           assoc C (P.src a) (P.src b) (P.src c) (P.src d) (P.src i) (P.src j) ≐
         assoc C a b c d i j * (P.phase p b c * P.phase p a j)

abbrev Diagonal (p : Polynomial) :=
  (∀ i, (P.src i).1 = (P.src i).2 ↔ i.1 = i.2) ∧
  (∀ a b, P.phase p (a,a) (b,b) ≐ 1)

noncomputable section
variable {z : ℂ} {n : ℕ} [NeZero n] (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
  (primitive : IsPrimitiveRoot z n)
  (q : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).BraidLaw
    ((C.symbols z).opposite (fun i j a => eval z (Input.rev W i j a))))
  (h : P.Checks C W) (coh : ∀ a, P.Associative C a)

def lift : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).Relabel := by
  have support := h.1
  have left := h.2.1
  have right := h.2.2.1
  have vac := h.2.2.2.1
  have prodEq := h.2.2.2.2.1
  have lunit := h.2.2.2.2.2.1
  have runit := h.2.2.2.2.2.2.1
  have braid := h.2.2.2.2.2.2.2
  let D := (C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))
  let e : Label r ≃ Label r := ⟨P.src,P.dst,left,right⟩
  have law (a b i : Label r) : D.N a b i = true ↔ i = P.prod a b := by
    simp [D,paired,Input.symbols,support,prod,Prod.ext_iff]
  have perm (a b i : Label r) : D.N (e a) (e b) (e i) = D.N a b i := by
    apply Bool.eq_iff_iff.mpr
    rw [law,law,show P.prod (e a) (e b) = e (P.prod a b) from prodEq a b,e.injective.eq_iff]
  refine ⟨e,fun a b _ => eval z (P.phase p a b),vac,perm,?_,?_,?_,?_,?_⟩
  · intro a b _
    rw [phase,power_eval root,generator_eval root]
    exact pow_ne_zero _ (primitive.ne_zero (NeZero.ne _))
  · intro a
    exact (eval_same (z := z) (lunit a)).trans eval_one
  · intro a
    exact (eval_same (z := z) (runit a)).trans eval_one
  · intro a b c d i j
    by_cases path : i = P.prod a b ∧ j = P.prod b c ∧ d = P.prod i c
    · obtain ⟨rfl,rfl,rfl⟩ := path
      simpa only [assoc,eval_mul root,paired,Input.symbols,e] using!
        eval_same (z := z) (coh a b c)
    have zero : D.F a b c d i j = 0 := by
      by_contra ne
      obtain ⟨ha,hb,_,hc⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨(law _ _ _).mp hc,(law _ _ _).mp ha,(law _ _ _).mp hb⟩
    have zero' : D.F (e a) (e b) (e c) (e d) (e i) (e j) = 0 := by
      by_contra ne
      obtain ⟨ha,hb,_,hc⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨(law _ _ _).mp ((perm _ _ _).symm.trans hc),
        (law _ _ _).mp ((perm _ _ _).symm.trans ha),(law _ _ _).mp ((perm _ _ _).symm.trans hb)⟩
    rw [zero,zero',mul_zero,zero_mul]
  · intro a b i hi
    obtain rfl := (law a b i).mp hi
    simpa only [crossing,eval_mul root,paired,Input.symbols,e] using!
      eval_same (z := z) (braid a b)

theorem action :
    let T := P.lift C W root primitive q h coh
    letI := ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).monoidal q.toFusion
    letI := q.braided
    T.functor.IsEquivalence ∧ T.functor.Additive ∧ T.functor.Linear ℂ ∧
    Nonempty T.functor.Braided ∧ ∀ i,
      Nonempty (T.functor.obj (point (Input.pairIndex i)) ≅ point (Input.pairIndex (P.image i))) := by
  let T := P.lift C W root primitive q h coh
  refine ⟨T.equiv,T.additive,T.linear,⟨T.braided q⟩,?_⟩
  intro i
  apply T.on_simple
  change P.src (Input.pairIndex (P.image i)) = Input.pairIndex i
  simpa only [dst,Input.pairIndex,Equiv.apply_symm_apply] using h.2.2.1 (Input.pairIndex i)

theorem preserves (diag : P.Diagonal p) :
    (P.lift C W root primitive q h coh).PreservesDiagonal := by
  exact ⟨diag.1,fun a b _ => (eval_same (z := z) (diag.2 a b)).trans eval_one⟩

end
end PointAction

/-- Finite evidence for a relabeling of any multiplicity-free chiral double,
without assuming unique fusion products. The tensorator is a root of unity on
each fusion channel, so a change of vertex gauge is covered. -/
structure GeneralAction (r : ℕ) where
  image : Fin (r*r) → Fin (r*r)
  preimage : Fin (r*r) → Fin (r*r)
  angle : Fin (r*r) → Fin (r*r) → Fin (r*r) → ℕ

namespace GeneralAction
variable {r : ℕ} [NeZero r] (P : GeneralAction r) {p : Polynomial}
    (C : Input p r) (W : Witness p)

abbrev Label (r : ℕ) := Fin r × Fin r

def src (a : Label r) := Input.pairIndex (P.preimage (finProdFinEquiv a))
def dst (a : Label r) := Input.pairIndex (P.image (finProdFinEquiv a))
def fusion (a b c : Label r) : Bool := C.N a.1 b.1 c.1 && C.N a.2 b.2 c.2
def phase (p : Polynomial) (a b c : Label r) :=
  power (generator p) (P.angle (finProdFinEquiv a) (finProdFinEquiv b) (finProdFinEquiv c))
def crossing (a b c : Label r) :=
  C.R a.1 b.1 c.1 * Input.rev W a.2 b.2 c.2
def assoc (a b c d i j : Label r) :=
  C.F a.1 b.1 c.1 d.1 i.1 j.1 * C.G a.2 b.2 c.2 d.2 i.2 j.2

abbrev Checks :=
  (∀ i, P.dst (P.src i) = i) ∧ (∀ i, P.src (P.dst i) = i) ∧
  P.src 0 = 0 ∧
  (∀ a b c, fusion C (P.src a) (P.src b) (P.src c) = fusion C a b c) ∧
  (∀ a, P.phase p 0 a a ≐ 1) ∧ (∀ a, P.phase p a 0 a ≐ 1) ∧
  (∀ a b c, fusion C a b c = true →
    P.phase p a b c * crossing C W (P.src a) (P.src b) (P.src c) ≐
      crossing C W a b c * P.phase p b a c)

abbrev Associative (a : Label r) :=
  ∀ b i, fusion C a b i = true →
    ∀ c j, fusion C b c j = true →
      ∀ d, fusion C i c d = true → fusion C a j d = true →
        P.phase p a b i * P.phase p i c d *
          assoc C (P.src a) (P.src b) (P.src c) (P.src d) (P.src i) (P.src j) ≐
        assoc C a b c d i j * (P.phase p b c j * P.phase p a j d)

abbrev Diagonal (p : Polynomial) :=
  (∀ i, (P.src i).1 = (P.src i).2 ↔ i.1 = i.2) ∧
  (∀ a b c, P.phase p (a,a) (b,b) (c,c) ≐ 1)

noncomputable section
variable {z : ℂ} {n : ℕ} [NeZero n] (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
  (primitive : IsPrimitiveRoot z n)
  (q : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).BraidLaw
    ((C.symbols z).opposite (fun i j a => eval z (Input.rev W i j a))))
  (h : P.Checks C W) (coh : ∀ a, P.Associative C a)

def lift : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).Relabel := by
  have left := h.1
  have right := h.2.1
  have vac := h.2.2.1
  have perm := h.2.2.2.1
  have lunit := h.2.2.2.2.1
  have runit := h.2.2.2.2.2.1
  have braid := h.2.2.2.2.2.2
  let D := (C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))
  let e : Label r ≃ Label r := ⟨P.src,P.dst,left,right⟩
  refine ⟨e,fun a b c => eval z (P.phase p a b c),vac,perm,?_,?_,?_,?_,?_⟩
  · intro a b c
    rw [phase,power_eval root,generator_eval root]
    exact pow_ne_zero _ (primitive.ne_zero (NeZero.ne _))
  · intro a
    exact (eval_same (z := z) (lunit a)).trans eval_one
  · intro a
    exact (eval_same (z := z) (runit a)).trans eval_one
  · intro a b c d i j
    by_cases path :
        fusion C a b i = true ∧ fusion C b c j = true ∧
        fusion C i c d = true ∧ fusion C a j d = true
    · obtain ⟨h1,h2,h3,h4⟩ := path
      simpa only [assoc,eval_mul root,paired,Input.symbols,e] using!
        eval_same (z := z) (coh a b i h1 c j h2 d h3 h4)
    have zero : D.F a b c d i j = 0 := by
      by_contra ne
      obtain ⟨h2,h3,h4,h1⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨h1,h2,h3,h4⟩
    have zero' : D.F (e a) (e b) (e c) (e d) (e i) (e j) = 0 := by
      by_contra ne
      obtain ⟨h2,h3,h4,h1⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨(perm _ _ _).symm.trans h1,(perm _ _ _).symm.trans h2,
        (perm _ _ _).symm.trans h3,(perm _ _ _).symm.trans h4⟩
    rw [zero,zero',mul_zero,zero_mul]
  · intro a b c hn
    simpa only [crossing,eval_mul root,paired,Input.symbols,e] using!
      eval_same (z := z) (braid a b c hn)

theorem action :
    let T := P.lift C W root primitive q h coh
    letI := ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).monoidal q.toFusion
    letI := q.braided
    T.functor.IsEquivalence ∧ T.functor.Additive ∧ T.functor.Linear ℂ ∧
    Nonempty T.functor.Braided ∧ ∀ i,
      Nonempty (T.functor.obj (point (Input.pairIndex i)) ≅ point (Input.pairIndex (P.image i))) := by
  let T := P.lift C W root primitive q h coh
  refine ⟨T.equiv,T.additive,T.linear,⟨T.braided q⟩,?_⟩
  intro i
  apply T.on_simple
  change P.src (Input.pairIndex (P.image i)) = Input.pairIndex i
  simpa only [dst,Input.pairIndex,Equiv.apply_symm_apply] using h.2.1 (Input.pairIndex i)

theorem preserves (diag : P.Diagonal p) :
    (P.lift C W root primitive q h coh).PreservesDiagonal := by
  exact ⟨diag.1,fun a b c => (eval_same (z := z) (diag.2 a b c)).trans eval_one⟩

end
end GeneralAction

/-- Factorized relabeling `(a₁, a₂) ↦ (left a₁, right a₂)` of a chiral double,
with independent channel tensorators on the chiral and reverse-chiral factors.
Checking `F` and `G` on `Fin r` instead of `Fin r × Fin r` keeps associativity
linear in the input table size. -/
structure FactorAction (r : ℕ) where
  leftImage : Fin r → Fin r
  leftPreimage : Fin r → Fin r
  rightImage : Fin r → Fin r
  rightPreimage : Fin r → Fin r
  leftAngle : Fin r → Fin r → Fin r → ℕ
  rightAngle : Fin r → Fin r → Fin r → ℕ

namespace FactorAction
variable {r : ℕ} [NeZero r] (P : FactorAction r) {p : Polynomial}
    (C : Input p r) (W : Witness p)

abbrev Label (r : ℕ) := Fin r × Fin r

def src (a : Label r) : Label r := (P.leftPreimage a.1, P.rightPreimage a.2)
def dst (a : Label r) : Label r := (P.leftImage a.1, P.rightImage a.2)
def phaseL (p : Polynomial) (a b c : Fin r) := power (generator p) (P.leftAngle a b c)
def phaseR (p : Polynomial) (a b c : Fin r) := power (generator p) (P.rightAngle a b c)

abbrev Checks :=
  (∀ i, P.leftImage (P.leftPreimage i) = i) ∧
  (∀ i, P.leftPreimage (P.leftImage i) = i) ∧
  (∀ i, P.rightImage (P.rightPreimage i) = i) ∧
  (∀ i, P.rightPreimage (P.rightImage i) = i) ∧
  P.leftPreimage 0 = 0 ∧ P.rightPreimage 0 = 0 ∧
  (∀ a b c, C.N (P.leftPreimage a) (P.leftPreimage b) (P.leftPreimage c) = C.N a b c) ∧
  (∀ a b c, C.N (P.rightPreimage a) (P.rightPreimage b) (P.rightPreimage c) = C.N a b c) ∧
  (∀ a, P.phaseL p 0 a a ≐ 1) ∧ (∀ a, P.phaseL p a 0 a ≐ 1) ∧
  (∀ a, P.phaseR p 0 a a ≐ 1) ∧ (∀ a, P.phaseR p a 0 a ≐ 1) ∧
  (∀ a b c, C.N a b c = true →
    P.phaseL p a b c * C.R (P.leftPreimage a) (P.leftPreimage b) (P.leftPreimage c) ≐
      C.R a b c * P.phaseL p b a c) ∧
  (∀ a b c, C.N a b c = true →
    P.phaseR p a b c * Input.rev W (P.rightPreimage a) (P.rightPreimage b) (P.rightPreimage c) ≐
      Input.rev W a b c * P.phaseR p b a c)

abbrev AssocLeft :=
  ∀ a b i, C.N a b i = true →
    ∀ c j, C.N b c j = true →
      ∀ d, C.N i c d = true → C.N a j d = true →
        P.phaseL p a b i * P.phaseL p i c d *
          C.F (P.leftPreimage a) (P.leftPreimage b) (P.leftPreimage c)
            (P.leftPreimage d) (P.leftPreimage i) (P.leftPreimage j) ≐
        C.F a b c d i j * (P.phaseL p b c j * P.phaseL p a j d)

abbrev AssocRight :=
  ∀ a b i, C.N a b i = true →
    ∀ c j, C.N b c j = true →
      ∀ d, C.N i c d = true → C.N a j d = true →
        P.phaseR p a b i * P.phaseR p i c d *
          C.G (P.rightPreimage a) (P.rightPreimage b) (P.rightPreimage c)
            (P.rightPreimage d) (P.rightPreimage i) (P.rightPreimage j) ≐
        C.G a b c d i j * (P.phaseR p b c j * P.phaseR p a j d)

abbrev Diagonal (p : Polynomial) :=
  (∀ a, P.leftPreimage a = P.rightPreimage a) ∧
  (∀ a b c, P.phaseL p a b c * P.phaseR p a b c ≐ 1)

noncomputable section
variable {z : ℂ} {n : ℕ} [NeZero n] (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
  (primitive : IsPrimitiveRoot z n)
  (q : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).BraidLaw
    ((C.symbols z).opposite (fun i j a => eval z (Input.rev W i j a))))
  (h : P.Checks C W) (hl : P.AssocLeft C) (hr : P.AssocRight C)

def lift : ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).Relabel := by
  obtain ⟨hl1,hl2,hr1,hr2,hv1,hv2,hn1,hn2,hu1,hu2,hu3,hu4,hb1,hb2⟩ := h
  let D := (C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))
  let e : Label r ≃ Label r :=
    ⟨P.src,P.dst,fun a => Prod.ext (hl1 a.1) (hr1 a.2),fun a => Prod.ext (hl2 a.1) (hr2 a.2)⟩
  have perm (a b c : Label r) : D.N (e a) (e b) (e c) = D.N a b c := by
    simp [D,paired,Input.symbols,e,src,hn1,hn2]
  refine ⟨e,fun a b c => eval z (P.phaseL p a.1 b.1 c.1) * eval z (P.phaseR p a.2 b.2 c.2),
    Prod.ext hv1 hv2,perm,?_,?_,?_,?_,?_⟩
  · intro a b c
    rw [phaseL,phaseR,power_eval root,power_eval root,generator_eval root]
    exact mul_ne_zero (pow_ne_zero _ (primitive.ne_zero (NeZero.ne _)))
      (pow_ne_zero _ (primitive.ne_zero (NeZero.ne _)))
  · intro a
    change eval z (P.phaseL p 0 a.1 a.1) * eval z (P.phaseR p 0 a.2 a.2) = 1
    rw [(eval_same (z := z) (hu1 a.1)).trans eval_one,
      (eval_same (z := z) (hu3 a.2)).trans eval_one,one_mul]
  · intro a
    change eval z (P.phaseL p a.1 0 a.1) * eval z (P.phaseR p a.2 0 a.2) = 1
    rw [(eval_same (z := z) (hu2 a.1)).trans eval_one,
      (eval_same (z := z) (hu4 a.2)).trans eval_one,one_mul]
  · intro a b c d i j
    by_cases path :
        D.N a b i = true ∧ D.N b c j = true ∧ D.N i c d = true ∧ D.N a j d = true
    · obtain ⟨h1,h2,h3,h4⟩ := path
      obtain ⟨h1l,h1r⟩ := Bool.and_eq_true_iff.mp h1
      obtain ⟨h2l,h2r⟩ := Bool.and_eq_true_iff.mp h2
      obtain ⟨h3l,h3r⟩ := Bool.and_eq_true_iff.mp h3
      obtain ⟨h4l,h4r⟩ := Bool.and_eq_true_iff.mp h4
      have el := eval_same (z := z) (hl a.1 b.1 i.1 h1l c.1 j.1 h2l d.1 h3l h4l)
      have er := eval_same (z := z) (hr a.2 b.2 i.2 h1r c.2 j.2 h2r d.2 h3r h4r)
      simp only [eval_mul root] at el er
      change (eval z (P.phaseL p a.1 b.1 i.1) * eval z (P.phaseR p a.2 b.2 i.2)) *
        (eval z (P.phaseL p i.1 c.1 d.1) * eval z (P.phaseR p i.2 c.2 d.2)) *
        (eval z (C.F (P.leftPreimage a.1) (P.leftPreimage b.1) (P.leftPreimage c.1)
          (P.leftPreimage d.1) (P.leftPreimage i.1) (P.leftPreimage j.1)) *
         eval z (C.G (P.rightPreimage a.2) (P.rightPreimage b.2) (P.rightPreimage c.2)
          (P.rightPreimage d.2) (P.rightPreimage i.2) (P.rightPreimage j.2))) =
        (eval z (C.F a.1 b.1 c.1 d.1 i.1 j.1) * eval z (C.G a.2 b.2 c.2 d.2 i.2 j.2)) *
        ((eval z (P.phaseL p b.1 c.1 j.1) * eval z (P.phaseR p b.2 c.2 j.2)) *
         (eval z (P.phaseL p a.1 j.1 d.1) * eval z (P.phaseR p a.2 j.2 d.2)))
      calc
        _ = (eval z (P.phaseL p a.1 b.1 i.1) * eval z (P.phaseL p i.1 c.1 d.1) *
              eval z (C.F (P.leftPreimage a.1) (P.leftPreimage b.1) (P.leftPreimage c.1)
                (P.leftPreimage d.1) (P.leftPreimage i.1) (P.leftPreimage j.1))) *
            (eval z (P.phaseR p a.2 b.2 i.2) * eval z (P.phaseR p i.2 c.2 d.2) *
              eval z (C.G (P.rightPreimage a.2) (P.rightPreimage b.2) (P.rightPreimage c.2)
                (P.rightPreimage d.2) (P.rightPreimage i.2) (P.rightPreimage j.2))) := by ring
        _ = (eval z (C.F a.1 b.1 c.1 d.1 i.1 j.1) *
              (eval z (P.phaseL p b.1 c.1 j.1) * eval z (P.phaseL p a.1 j.1 d.1))) *
            (eval z (C.G a.2 b.2 c.2 d.2 i.2 j.2) *
              (eval z (P.phaseR p b.2 c.2 j.2) * eval z (P.phaseR p a.2 j.2 d.2))) := by rw [el,er]
        _ = _ := by ring
    have zero : D.F a b c d i j = 0 := by
      by_contra ne
      obtain ⟨h2,h3,h4,h1⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨h1,h2,h3,h4⟩
    have zero' : D.F (e a) (e b) (e c) (e d) (e i) (e j) = 0 := by
      by_contra ne
      obtain ⟨h2,h3,h4,h1⟩ := q.forward _ _ _ _ _ _ ne
      exact path ⟨(perm _ _ _).symm.trans h1,(perm _ _ _).symm.trans h2,
        (perm _ _ _).symm.trans h3,(perm _ _ _).symm.trans h4⟩
    rw [zero,zero',mul_zero,zero_mul]
  · intro a b c hn
    obtain ⟨hnl,hnr⟩ := Bool.and_eq_true_iff.mp hn
    have el := eval_same (z := z) (hb1 a.1 b.1 c.1 hnl)
    have er := eval_same (z := z) (hb2 a.2 b.2 c.2 hnr)
    simp only [eval_mul root] at el er
    change (eval z (P.phaseL p a.1 b.1 c.1) * eval z (P.phaseR p a.2 b.2 c.2)) *
      (eval z (C.R (P.leftPreimage a.1) (P.leftPreimage b.1) (P.leftPreimage c.1)) *
       eval z (Input.rev W (P.rightPreimage a.2) (P.rightPreimage b.2) (P.rightPreimage c.2))) =
      (eval z (C.R a.1 b.1 c.1) * eval z (Input.rev W a.2 b.2 c.2)) *
      (eval z (P.phaseL p b.1 a.1 c.1) * eval z (P.phaseR p b.2 a.2 c.2))
    calc
      _ = (eval z (P.phaseL p a.1 b.1 c.1) *
            eval z (C.R (P.leftPreimage a.1) (P.leftPreimage b.1) (P.leftPreimage c.1))) *
          (eval z (P.phaseR p a.2 b.2 c.2) *
            eval z (Input.rev W (P.rightPreimage a.2) (P.rightPreimage b.2) (P.rightPreimage c.2))) := by ring
      _ = (eval z (C.R a.1 b.1 c.1) * eval z (P.phaseL p b.1 a.1 c.1)) *
          (eval z (Input.rev W a.2 b.2 c.2) * eval z (P.phaseR p b.2 a.2 c.2)) := by rw [el,er]
      _ = _ := by ring

theorem action (image : Fin (r*r) → Fin (r*r))
    (himg : ∀ i, P.dst (Input.pairIndex i) = Input.pairIndex (image i)) :
    let T := P.lift C W root primitive q h hl hr
    letI := ((C.symbols z).paired (fun i j a => eval z (Input.rev W i j a))).monoidal q.toFusion
    letI := q.braided
    T.functor.IsEquivalence ∧ T.functor.Additive ∧ T.functor.Linear ℂ ∧
    Nonempty T.functor.Braided ∧ ∀ i,
      Nonempty (T.functor.obj (point (Input.pairIndex i)) ≅ point (Input.pairIndex (image i))) := by
  let T := P.lift C W root primitive q h hl hr
  refine ⟨T.equiv,T.additive,T.linear,⟨T.braided q⟩,?_⟩
  intro i
  apply T.on_simple
  change P.src (Input.pairIndex (image i)) = Input.pairIndex i
  rw [← himg i]
  exact Prod.ext (h.2.1 _) (h.2.2.2.1 _)

theorem preserves (diag : P.Diagonal p) :
    (P.lift C W root primitive q h hl hr).PreservesDiagonal := by
  refine ⟨?_,?_⟩
  · intro i
    change P.leftPreimage i.1 = P.rightPreimage i.2 ↔ i.1 = i.2
    constructor
    · intro eq
      rw [← diag.1 i.2] at eq
      have inj : Function.Injective P.leftPreimage :=
        Function.LeftInverse.injective h.1
      exact inj eq
    · intro eq
      rw [eq,diag.1]
  · intro a b c
    have e := eval_same (z := z) (diag.2 a b c)
    rw [eval_mul root,eval_one] at e
    exact e

end
end FactorAction
end WeylLib.Chiral
