import WeylLib.ModuleStructure

namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory MonoidalCategory
open scoped MonObj
universe v u

/-- The free module adjunction is linear, so it preserves Hom dimensions. -/
noncomputable def freeHomLinear {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
    (A : CondensableAlgebra C) (X : C) (M : A.Modules) :
    (A.freeObj X ⟶ M) ≃ₗ[ℂ] (X ⟶ M.X) where
  __ := A.freeHom X M
  map_add' f g := by
    change (λ_ X).inv ≫ η[A.X] ▷ X ≫ (f.hom + g.hom) =
      ((λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom) + ((λ_ X).inv ≫ η[A.X] ▷ X ≫ g.hom)
    erw [Preadditive.comp_add,Preadditive.comp_add]
  map_smul' z f := by
    change (λ_ X).inv ≫ η[A.X] ▷ X ≫ (z • f.hom) =
      z • ((λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom)
    erw [Linear.comp_smul,Linear.comp_smul]

end WeylLib.Topo.CondensableAlgebra
