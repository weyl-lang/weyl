import WeylLib.DoubleModulesCoherence
import WeylLib.DoubleModulesVec

/-! The identity-coset summand preserves the ordinary graded product. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


open Relative Corner

namespace Electric
variable (triv : ∀ x : B.H, x = 1) (M N : B.Modules)

theorem right_unit_block (t : G) (x : M.X.carrier) :
    Relative.right M x (B.basis 1 t) = actOn M 1 t x := by
  rw [right_basis]
  simp only [source,Subgroup.coe_one,mul_one,inv_mul_cancel,M.X.data.identity _ (M.X.mem _)]

theorem regular (t : G) :
    B.electric.proj (U B) (B.basis 1 t) =
      lin μ[B.A.X] (B.basis 1 1 ⊗ₜ[ℂ] B.basis 1 t) := rfl

theorem regular_fixed (B : BoundaryData G) : B.electric.proj (U B) (e B) = e B := by
  erw [e,regular,product,B.normalized,Units.val_one,one_smul,one_mul]

include triv in
theorem block_span (x : B.H) (t : G) :
    ∃ z : ℂ, B.electric.proj (U B) (B.basis x t) = z • e B := by
  rw [triv x]
  by_cases ht : t = 1
  · subst t
    exact ⟨1,(regular_fixed B).trans (one_smul ℂ _).symm⟩
  refine ⟨0,?_⟩
  have z : lin μ[B.A.X] (B.basis 1 1 ⊗ₜ[ℂ] B.basis 1 t) = (0 : B.V) := by
    apply Subtype.ext
    rw [B.prod_eval]
    simpa only [basis,inv_inv,Submodule.coe_zero] using different_blocks B.H B.ω B.cocycle
      (fun g : G => g⁻¹) (transversal triv) (Ne.symm ht) 1 1
  erw [regular,z,zero_smul]

theorem quotient_cut (v : M.X.carrier) (w : N.X.carrier) :
    B.electric.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) =
      q M N (B.electric.proj M v ⊗ₜ[ℂ] w) := linear M N v _ w

theorem quotient_cut_pair (v : M.X.carrier) (w : N.X.carrier) :
    q M N (B.electric.proj M v ⊗ₜ[ℂ] B.electric.proj N w) =
      B.electric.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) := by
  have b := balance M N (B.electric.proj M v) (B.basis 1 1) w
  rw [right_unit_block] at b
  change q M N (B.electric.proj M (B.electric.proj M v) ⊗ₜ[ℂ] w) = _ at b
  rw [B.electric.idem] at b
  rw [quotient_cut]
  exact b.symm

theorem quotient_range (v : M.X.carrier) (w : N.X.carrier) :
    B.electric.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) ∈
      LinearMap.range (B.electric.compare M N) :=
  ⟨B.electric.cut M v ⊗ₜ[ℂ] B.electric.cut N w,quotient_cut_pair M N v w⟩

include triv in
theorem project_cut (g : G) (v : M.X.carrier) :
    B.electric.cut M (actOn M 1 g v) = if 1 = g then B.electric.cut M v else 0 := by
  apply Subtype.ext
  change actOn M 1 1 (actOn M 1 g v) = _
  rw [project triv]
  split
  · next h => rw [← h]; rfl
  · rfl

include triv in
theorem injective : Function.Injective (B.electric.compare M N) := by
  let l := TensorProduct.map (B.electric.cut M) (B.electric.cut N)
  obtain ⟨r,hr⟩ := balanced M N l (by
    intro v x t w
    rw [triv x,right_unit_block]
    unfold l
    rw [TensorProduct.map_tmul,TensorProduct.map_tmul,project_cut triv,project_cut triv]
    split <;> simp)
  have inv : r.comp (B.electric.compare M N) = LinearMap.id := by
    apply TensorProduct.ext'
    intro x y
    rw [LinearMap.comp_apply,compare_apply,← LinearMap.comp_apply,hr]
    unfold l
    rw [TensorProduct.map_tmul]
    exact congrArg₂ (TensorProduct.tmul ℂ)
      (show B.electric.cut M x.val = x from Subtype.ext x.property)
      (show B.electric.cut N y.val = y from Subtype.ext y.property)
  exact Function.LeftInverse.injective (fun t => LinearMap.congr_fun inv t)

include triv in
theorem compatible : B.electric.Compatible where
  unit := regular_fixed B
  span := block_span triv
  scalar a := by
    change B.A.X.data.grade a (B.basis 1 1) = Sector.unitOp .electric a 1 • e B
    simp only [B.grade,Sector.unitOp,grade_scalar,source,Subgroup.coe_one,inv_one,one_mul]
    by_cases h : a = 1
    · simp [h,e]; rfl
    · simp [h,Ne.symm h]; rfl
  acts _ x := x.property
  closed M N x y := by
    rw [quotient_cut,B.electric.fixed]
  equivariant M N a x y := by
    change _ = (M ⊗ N).X.data.grade a _
    rw [Relative.grade,Sector.tensorOp,LinearMap.sum_apply,map_sum]
    exact Finset.sum_congr rfl (fun _ _ => rfl)
  injective := Electric.injective triv
  range := quotient_range

@[instance_reducible] def strong : (equivalence triv).functor.Monoidal :=
  (compatible triv).core.toMonoidal

end Electric
end
end WeylLib.Topo.DoubleRep.BoundaryData
