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
  refine ⟨e,fun a b => eval z (P.phase p a b),vac,perm,?_,?_,?_,?_,?_⟩
  · intro a b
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
  exact ⟨diag.1,fun a b => (eval_same (z := z) (diag.2 a b)).trans eval_one⟩

end
end PointAction
end WeylLib.Chiral
