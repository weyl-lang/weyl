import WeylLib.DoubleLift

/-!
# Words in braided autoequivalences of a double

A braided autoequivalence is bundled with its monoidal structure, so that a
composite of any length has a fixed type. The action on simple objects and
the transport of algebras are composed by one lemma each.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

/-- A braided autoequivalence of the representations of the double. -/
structure Autoequivalence (G : Type) [Group G] [Fintype G] [DecidableEq G] where
  functor : DoubleRep G ⥤ DoubleRep G
  braided : functor.Braided
  equivalence : functor.IsEquivalence

namespace Autoequivalence
attribute [instance] braided equivalence

variable (K L : Autoequivalence G)

/-- Bundle a functor with the instances found for it. -/
abbrev of (F : DoubleRep G ⥤ DoubleRep G) [b : F.Braided] [e : F.IsEquivalence] :
    Autoequivalence G := ⟨F,b,e⟩

/-- First K, then L. -/
def comp : Autoequivalence G where
  functor := K.functor ⋙ L.functor
  braided := inferInstance
  equivalence := inferInstance

variable {K L} {M : Autoequivalence G}

/-- The image of an object under a composite. The composite is named by an
equation, so that elaboration never compares the functors by unfolding. -/
theorem comp_object (e : M = K.comp L) {X Y Z : DoubleRep G}
    (h : Nonempty (K.functor.obj X ≅ Y)) (k : Nonempty (L.functor.obj Y ≅ Z)) :
    Nonempty (M.functor.obj X ≅ Z) := by
  subst e
  exact ⟨L.functor.mapIso h.some ≪≫ k.some⟩

/-- The image of an algebra under a composite. -/
theorem comp_algebra (e : M = K.comp L) {A B C : Mon (DoubleRep G)}
    (h : Nonempty (B ≅ K.functor.mapMon.obj A)) (k : Nonempty (C ≅ L.functor.mapMon.obj B)) :
    Nonempty (C ≅ M.functor.mapMon.obj A) := by
  subst e
  exact ⟨k.some ≪≫ L.functor.mapMon.mapIso h.some ≪≫
    (Functor.mapMonCompIso (F := K.functor) (G := L.functor)).symm.app A⟩

end Autoequivalence
end
end WeylLib.Topo.DoubleRep
