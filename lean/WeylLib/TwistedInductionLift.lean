import WeylLib.TwistedDoubleBoundaryTransport
import WeylLib.TwistedDetection
import WeylLib.CentralReflection

open CategoryTheory MonoidalCategory
open scoped MonObj
noncomputable section
namespace WeylLib.Topo.CondensableAlgebra
universe u v
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

instance : A.free.Additive where
  map_add {_ _ f g} := Mod.Hom.ext (show A.X ◁ (f + g) = _ from (tensorLeft A.X).map_add)

instance : A.free.Linear ℂ where
  map_smul f z := Mod.Hom.ext ((tensorLeft A.X).map_smul z f)

instance : A.free.Faithful where
  map_injective {X Y} f g h := by
    have t : A.X ◁ f = A.X ◁ g := congrArg Mod.Hom.hom h
    have := FusionCategory.unitSimple (C := C)
    have := mono_of_ne_zero_from_simple A.unit_ne_zero
    obtain ⟨s,hs⟩ := FusionCategory.mono_retraction η[A.X]
    have test (a : X ⟶ Y) : A.generate X ≫ A.X ◁ a ≫ s ▷ Y ≫ (λ_ Y).hom = a := by
      rw [generate,Category.assoc,← whisker_exchange_assoc,← comp_whiskerRight_assoc,hs,
        id_whiskerRight,Category.id_comp,leftUnitor_naturality,Iso.inv_hom_id_assoc]
    exact (test f).symm.trans (by rw [t,test])

end WeylLib.Topo.CondensableAlgebra

namespace WeylLib.Cohomology.TwistedDouble
open Topo
open scoped WeylLib.Topo.CondensableAlgebra
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : CondensableAlgebra (TwistedDouble ω))
  (Φ : A.Modules ⥤ Graded ω) [Φ.IsEquivalence] [Φ.Monoidal] [Φ.Additive] [Φ.Linear ℂ]
local instance : A.free.Monoidal := A.freeMonoidal

def inductionLift : TwistedDouble ω ⥤ TwistedDouble ω :=
  (A.presentation.compose Φ).lift

instance : (inductionLift A Φ).Monoidal :=
  inferInstanceAs (A.presentation.compose Φ).lift.Monoidal

instance : (inductionLift A Φ).Braided :=
  inferInstanceAs (A.presentation.compose Φ).lift.Braided

instance : (inductionLift A Φ).Additive where
  map_add {_ _ f g} := Center.ext _ _ (show (A.free ⋙ Φ).map (f + g) = _ from (A.free ⋙ Φ).map_add)

instance : (inductionLift A Φ).Linear ℂ where
  map_smul f z := Center.ext _ _ ((A.free ⋙ Φ).map_smul z f)

instance : (inductionLift A Φ).Faithful where
  map_injective h := (A.free ⋙ Φ).map_injective (congrArg Center.Hom.f h)

theorem inductionLift_equivalence : (inductionLift A Φ).IsEquivalence := by
  suffices (inductionLift A Φ).Full from equivalence_of_full _
  apply full_of_detection
  intro X s a ha
  obtain ⟨f,hf⟩ := Φ.map_surjective (show Φ.obj (A.freeObj X) ⟶ Φ.obj (A.freeObj (𝟙_ (TwistedDouble ω))) from a.f)
  have ne : f ≠ 0 := by
    rintro rfl
    exact ha (Center.ext _ _ (hf.symm.trans (Φ.map_zero _ _)))
  apply Twist.nondegenerate
  intro Y
  exact A.detect X Y f ne _ (Central.pull_loop A.free X Y f Φ (A.presentation.compose Φ) a hf)
end WeylLib.Cohomology.TwistedDouble
end
