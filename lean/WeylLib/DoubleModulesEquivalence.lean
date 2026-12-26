import WeylLib.DoubleModulesInduce

/-! Evaluation of an induced module at the identity is an isomorphism on
the identity block. Together with reconstruction this gives an equivalence
for any subgroup and any normalized twisting cocycle. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

namespace Hecke

variable (Y : Hecke B)

abbrev block := B.electric.space Y.induce

def evaluate : Y.block →ₗ[ℂ] Y.X.V where
  toFun s := (s.val : Y.sections).val 1
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem evaluate_act (s : Y.sections) (h : B.H) :
    s.val h.val = Y.act h (s.val 1) := by
  simpa only [one_mul] using s.property 1 h

theorem evaluate_op (s : Y.sections) (x : B.V) :
    (Y.op x s).val 1 = Y.rho x (s.val 1) := by
  erw [op_apply,B.A.X.data.identity _ (B.A.X.mem _)]

def evaluation : restrict Y.induce ⟶ Y :=
  ⟨Y.evaluate,by
    intro a s
    change Y.X.op (source a 1) (Y.evaluate s) = _
    simp only [source,inv_one,one_mul,mul_one]
    rfl,by
    intro h s
    change ((s : Y.block).val : Y.sections).val (h.val*1) = Y.act h (Y.evaluate s)
    rw [mul_one]
    exact Y.evaluate_act _ h,fun x s => Y.evaluate_op (s : Y.block).val x⟩

theorem zero_off (s : Y.block) {g : G} (hg : g ∉ B.H) :
    (s.val : Y.sections).val g = 0 := by
  have e : Y.op (B.basis 1 1) s.val = (s.val : Y.sections) := s.property
  have h := congrArg (fun x : Y.sections => x.val g) e
  erw [op_apply,B.act,one_mul,Y.outside 1 hg] at h
  exact h.symm

theorem evaluate_injective : Function.Injective Y.evaluate := by
  intro s t h
  apply Subtype.ext
  apply Subtype.ext
  funext g
  by_cases hg : g ∈ B.H
  · let k : B.H := ⟨g,hg⟩
    exact (Y.evaluate_act s.val k).trans ((congrArg (Y.act k) h).trans
      (Y.evaluate_act t.val k).symm)
  · exact (Y.zero_off s hg).trans (Y.zero_off t hg).symm

open scoped Classical in
def extendAtOne (v : Y.X.V) : Y.sections :=
  ⟨fun g => if hg : g ∈ B.H then Y.act ⟨g,hg⟩ v else 0,by
    intro g h
    dsimp only
    by_cases hg : g ∈ B.H
    · rw [dite_eq_left (B.H.mul_mem hg h.property),dite_eq_left hg,Y.product]
      rfl
    · have n : g*h.val ∉ B.H := fun e => hg ((B.H.mul_mem_cancel_right h.property).mp e)
      rw [dite_eq_right n,dite_eq_right hg,map_zero]⟩

theorem evaluate_surjective : Function.Surjective Y.evaluate := by
  intro v
  refine ⟨B.electric.cut Y.induce (Y.extendAtOne v),?_⟩
  change (Y.op (B.basis 1 1) (Y.extendAtOne v)).val 1 = _
  rw [evaluate_op,Y.fixed]
  unfold extendAtOne
  dsimp only
  rw [dite_eq_left B.H.one_mem]
  exact Y.identity v

def isoOfBijective {X Y : Hecke B} (f : X ⟶ Y) (bij : Function.Bijective f.map) : X ≅ Y :=
  let e := LinearEquiv.ofBijective f.map bij
  have inv : ∀ v, f.map (e.symm v) = v := e.apply_symm_apply
  { hom := f
    inv := ⟨e.symm.toLinearMap,by
      intro a v
      apply bij.injective
      change f.map (e.symm _) = f.map (X.X.op a (e.symm v))
      rw [inv,f.grade,inv],by
      intro h v
      apply bij.injective
      change f.map (e.symm _) = f.map (X.act h (e.symm v))
      rw [inv,f.act,inv],by
      intro x v
      apply bij.injective
      change f.map (e.symm _) = f.map (X.rho x (e.symm v))
      rw [inv,f.rho,inv]⟩
    hom_inv_id := Hom.ext (LinearMap.ext (fun v => e.symm_apply_apply v))
    inv_hom_id := Hom.ext (LinearMap.ext inv) }

def counit : restrict Y.induce ≅ Y :=
  isoOfBijective Y.evaluation ⟨Y.evaluate_injective,Y.evaluate_surjective⟩

theorem essSurj : (functor B).EssSurj where
  mem_essImage X := ⟨X.induce,⟨X.counit⟩⟩

/-- The internal boundary modules are equivalent as a category to
H-equivariant graded modules for the twisted subgroup algebra. -/
def equivalence (B : BoundaryData G) : B.Modules ≌ Hecke B :=
  letI : (functor B).IsEquivalence := ⟨faithful,full,essSurj⟩
  (functor B).asEquivalence

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
