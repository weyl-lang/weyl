import WeylLib.DoubleModulesTensor
import WeylLib.DoubleModules

/-! Element formulas for the balanced tensor product in a double. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

namespace Relative
variable (M N : B.Modules)

abbrev q : M.X.carrier ⊗[ℂ] N.X.carrier →ₗ[ℂ] (M ⊗ N).X.carrier :=
  lin (B.A.quotient M N)

def right : M.X.carrier →ₗ[ℂ] B.V →ₗ[ℂ] M.X.carrier :=
  TensorProduct.curry (lin (B.A.rightAction M))

theorem right_basis (x : B.H) (t : G) (v : M.X.carrier) :
    right M v (B.basis x t) = actOn M x t (M.X.data.act (source x.val t) v) := by
  change lin γ[B.A.X,M.X] (DoubleModule.crossing M.X.data B.A.X.data (v ⊗ₜ[ℂ] B.basis x t)) = _
  erw [DoubleModule.crossing_apply,
    Finset.sum_eq_single_of_mem (source x.val t) (Finset.mem_univ _)]
  · erw [B.grade,ite_eq_left rfl]
    rfl
  · intro b _ h
    erw [B.grade,ite_eq_right (Ne.symm h),TensorProduct.zero_tmul]

theorem right_mul (x y : B.V) (v : M.X.carrier) :
    right M (right M v x) y = right M v (lin μ[B.A.X] (x ⊗ₜ[ℂ] y)) :=
  (congrArg (fun f => lin f (v ⊗ₜ[ℂ] (x ⊗ₜ[ℂ] y)))
    (B.A.bimodule M).right_assoc).symm

theorem balance (v : M.X.carrier) (x : B.V) (w : N.X.carrier) :
    q M N (right M v x ⊗ₜ[ℂ] w) = q M N (v ⊗ₜ[ℂ] operation N x w) :=
  congrArg (fun f => lin f ((v ⊗ₜ[ℂ] x) ⊗ₜ[ℂ] w))
    (B.A.balance (B.A.bimodule M) (B.A.bimodule N))

theorem linear (v : M.X.carrier) (x : B.V) (w : N.X.carrier) :
    operation (M ⊗ N) x (q M N (v ⊗ₜ[ℂ] w)) = q M N (operation M x v ⊗ₜ[ℂ] w) :=
  congrArg (fun f => lin f (x ⊗ₜ[ℂ] (v ⊗ₜ[ℂ] w)))
    (B.A.leftπ (B.A.bimodule M) (B.A.bimodule N))

theorem grade (a : G) (v : M.X.carrier) (w : N.X.carrier) :
    (M ⊗ N).X.data.grade a (q M N (v ⊗ₜ[ℂ] w)) =
    ∑ b, q M N (M.X.data.grade b v ⊗ₜ[ℂ] N.X.data.grade (b⁻¹*a) w) := by
  have e := (B.A.quotient M N).property.1 a (v ⊗ₜ[ℂ] w)
  change q M N (DoubleModule.pairGrade M.X.data N.X.data a (v ⊗ₜ[ℂ] w)) = _ at e
  erw [← e,DoubleModule.pairGrade,LinearMap.sum_apply,map_sum]
  simp only [TensorProduct.map_tmul]

theorem act (t : G) (v : M.X.carrier) (w : N.X.carrier) :
    (M ⊗ N).X.data.act t (q M N (v ⊗ₜ[ℂ] w)) =
    q M N (M.X.data.act t v ⊗ₜ[ℂ] N.X.data.act t w) :=
  ((B.A.quotient M N).property.2 t (v ⊗ₜ[ℂ] w)).symm

theorem onto : Function.Surjective (q M N) := by
  have : Epi (B.A.quotient M N) := B.A.epi_π (B.A.bimodule M) (B.A.bimodule N)
  obtain ⟨s,hs⟩ := FusionCategory.epi_section (B.A.quotient M N)
  exact fun v => ⟨lin s v,congrArg (fun f => lin f v) hs⟩

variable {W : Type} [AddCommGroup W] [Module ℂ W]

/-- The underlying vector-space quotient is still a coequalizer. Indeed the
image of the difference map is split in the semisimple ambient category. -/
theorem factor {U V : DoubleRep G} (f g : U ⟶ V) (l : V.carrier →ₗ[ℂ] W)
    (h : l.comp (lin f) = l.comp (lin g)) :
    ∃ r : (Limits.coequalizer f g).carrier →ₗ[ℂ] W, r.comp (lin (Limits.coequalizer.π f g)) = l := by
  obtain ⟨t,ht⟩ := FusionCategory.inner_inverse (f-g)
  let p := 𝟙 V - t ≫ (f-g)
  have e : f ≫ p = g ≫ p := by
    rw [← sub_eq_zero,← Preadditive.sub_comp]
    unfold p
    rw [Preadditive.comp_sub,Category.comp_id,ht,sub_self]
  let s := Limits.coequalizer.desc p e
  refine ⟨l.comp (lin s),?_⟩
  apply LinearMap.ext
  intro v
  have e' : lin s (lin (Limits.coequalizer.π f g) v) = lin p v :=
    congrArg (fun u => lin u v) (Limits.coequalizer.π_desc p e)
  rw [LinearMap.comp_apply,LinearMap.comp_apply,e']
  change l (v - (lin f (lin t v) - lin g (lin t v))) = _
  rw [map_sub,map_sub,show l (lin f (lin t v)) = _ from LinearMap.congr_fun h (lin t v)]
  simp

theorem descend (l : M.X.carrier ⊗[ℂ] N.X.carrier →ₗ[ℂ] W)
    (h : ∀ v x w, l (right M v x ⊗ₜ[ℂ] w) = l (v ⊗ₜ[ℂ] operation N x w)) :
    ∃ r : (M ⊗ N).X.carrier →ₗ[ℂ] W, r.comp (q M N) = l := by
  apply factor (B.A.rightAction M ▷ N.X)
    ((α_ M.X B.A.X N.X).hom ≫ M.X ◁ γ[B.A.X,N.X])
  apply TensorProduct.ext_threefold
  exact h

theorem balanced (l : M.X.carrier ⊗[ℂ] N.X.carrier →ₗ[ℂ] W)
    (h : ∀ v x t w, l (right M v (B.basis x t) ⊗ₜ[ℂ] w) =
      l (v ⊗ₜ[ℂ] actOn N x t w)) :
    ∃ r : (M ⊗ N).X.carrier →ₗ[ℂ] W, r.comp (q M N) = l := by
  apply descend
  intro v x w
  let u := ((TensorProduct.mk ℂ M.X.carrier N.X.carrier).flip w).comp (right M v)
  let z := (TensorProduct.mk ℂ M.X.carrier N.X.carrier v).comp ((operation N).flip w)
  have e : l.comp u = l.comp z := B.ext (fun y t => h v y t w)
  exact LinearMap.congr_fun e x

end Relative
end
end WeylLib.Topo.DoubleRep.BoundaryData
