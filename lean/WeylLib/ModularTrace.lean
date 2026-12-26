import WeylLib.ModularObstructions
import WeylLib.Split
import Mathlib.Analysis.Complex.Polynomial.Basic

namespace WeylLib.Topo.ModularCategory
open CategoryTheory CategoryTheory.Limits
noncomputable section
universe v u
variable {C : Type u} [M : ModularCategory.{v} C] {X Y : C}

attribute [local instance] FusionCategory.homFinite

private def weighted (X : C) : (X ⟶ X) →ₗ[ℂ] ℂ where
  toFun := linkTrace
  map_add' f g := by
    unfold linkTrace
    have add (Z : C) : Linear.rightComp ℂ Z (f + g) =
        Linear.rightComp ℂ Z f + Linear.rightComp ℂ Z g := by
      ext a
      simp
    simp only [add,map_add,mul_add,Finset.sum_add_distrib]
  map_smul' r f := by
    unfold linkTrace
    have smul (Z : C) : Linear.rightComp ℂ Z (r • f) =
        r • Linear.rightComp ℂ Z f := by
      ext a
      simp
    simp only [smul,map_smul,RingHom.id_apply,Finset.smul_sum,mul_smul_comm]

private theorem weighted_cyclic (f : X ⟶ Y) (g : Y ⟶ X) :
    weighted X (f ≫ g) = weighted Y (g ≫ f) := by
  change linkTrace (f ≫ g) = linkTrace (g ≫ f)
  unfold linkTrace
  apply Finset.sum_congr rfl
  intro i _
  have comp {A B : C} (h : A ⟶ B) (k : B ⟶ A) (Z : C) :
      Linear.rightComp ℂ Z (h ≫ k) =
      (Linear.rightComp ℂ Z k).comp (Linear.rightComp ℂ Z h) := by
    ext a
    simp
  rw [comp, comp g, LinearMap.trace_comp_comm']

variable (D : Split.Dimension C) (dim : ∀ X, M.fpdim X = D.size X)

include dim in
private theorem simple_trace [Simple X] (f : X ⟶ X) :
    weighted X f = D.trace X f := by
  obtain ⟨c,rfl⟩ := endomorphism_simple_eq_smul_id ℂ f
  rw [map_smul,map_smul,D.trace_id]
  congr 1
  have id (Z : C) : Linear.rightComp ℂ Z (𝟙 X) = LinearMap.id := by
    ext a
    simp
  have h := congrArg Complex.ofReal (FusionCategory.dim_by_channels inferInstance X)
  change linkTrace (𝟙 X) = (D.size X : ℂ)
  simp only [linkTrace,id,LinearMap.trace_id]
  simp only [Complex.ofReal_sum, Complex.ofReal_mul, Complex.ofReal_natCast] at h
  rw [dim X, Complex.ofReal_natCast] at h
  exact (Finset.sum_congr rfl fun i _ => mul_comm _ _).trans h.symm

include dim in
/-- A concrete cyclic trace with the given positive dimensions computes
the same trace as the weighted sum over the simple blocks. -/
theorem linkTrace_of_dimension (f : X ⟶ X) : linkTrace f = D.trace X f := by
  obtain ⟨n,k,⟨e⟩⟩ := M.decompose X
  let Z := fun j => M.representative (k j)
  let proj := fun j => e.hom ≫ biproduct.π Z j
  let inc := fun j => biproduct.ι Z j ≫ e.inv
  have spl : ∑ j, proj j ≫ inc j ≫ f = f := by
    simp only [proj,inc,Category.assoc,← Preadditive.comp_sum]
    simp only [← Category.assoc (biproduct.π Z _),← Preadditive.sum_comp,biproduct.total,
      Category.id_comp,Iso.hom_inv_id_assoc]
  change weighted X f = D.trace X f
  rw [← spl,map_sum,map_sum]
  apply Finset.sum_congr rfl
  intro j _
  have : Simple (Z j) := M.simple (k j)
  rw [weighted_cyclic, D.cyclic, simple_trace D dim]

end
end WeylLib.Topo.ModularCategory
