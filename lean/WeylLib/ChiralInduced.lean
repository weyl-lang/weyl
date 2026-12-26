import WeylLib.FreeMonoidal
import Mathlib.CategoryTheory.Adjunction.FullyFaithful

namespace WeylLib.Chiral
open CategoryTheory WeylLib.Topo
open scoped CondensableAlgebra
noncomputable section
universe u v
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
    {V : Type*} [Category* V] [MonoidalCategory V] (A : CondensableAlgebra C)
    {i : V ⥤ C} {r : C ⥤ V} (adj : i ⊣ r)
    (full : (Mod.forget A.X ⋙ r).IsEquivalence)

/-- Both structure maps are isomorphisms and the unit and counit of the
equivalence are monoidal transformations. -/
structure Strong {X Y : Type*} [Category* X] [Category* Y] [MonoidalCategory X]
    [MonoidalCategory Y] (e : X ≌ Y) where
  [forward : e.functor.Monoidal]
  [backward : e.inverse.Monoidal]
  coherent : e.IsMonoidal

def Strong.inverseOf {X Y : Type*} [Category* X] [Category* Y] [MonoidalCategory X]
    [MonoidalCategory Y] (e : X ≌ Y) [e.functor.Monoidal] : Strong e.symm := by
  letI := e.inverseMonoidal
  exact { coherent := inferInstanceAs e.symm.IsMonoidal }

def induced (adj : i ⊣ r) (full : (Mod.forget A.X ⋙ r).IsEquivalence) :
    V ≌ A.Modules := by
  letI := full
  exact (adj.comp A.adjunction).toEquivalence

def strong [i.Monoidal] : Strong (induced A adj full).symm := by
  letI := A.freeMonoidal
  letI : (induced A adj full).functor.Monoidal := inferInstanceAs (i ⋙ A.free).Monoidal
  exact Strong.inverseOf (induced A adj full)

end
end WeylLib.Chiral
