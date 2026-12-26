import WeylLib.ChiralMonoidal
import Mathlib.Algebra.Category.FGModuleCat.Abelian
import Mathlib.CategoryTheory.Abelian.Transfer
import Mathlib.CategoryTheory.Abelian.FunctorCategory
import Mathlib.CategoryTheory.Monoidal.Linear

namespace WeylLib.Chiral.Symbols
open CategoryTheory CategoryTheory.Limits
noncomputable section
variable {L : Type}

scoped instance familyPreadditive : Preadditive (Family L) where
  homGroup X Y := inferInstanceAs (AddCommGroup (∀ i, X i ⟶ Y i))
  add_comp X Y Z f g k := by funext i; exact Preadditive.add_comp _ _ _ (f i) (g i) (k i)
  comp_add X Y Z f g k := by funext i; exact Preadditive.comp_add _ _ _ (f i) (g i) (k i)

scoped instance familyLinear : Linear ℂ (Family L) where
  homModule X Y := inferInstanceAs (Module ℂ (∀ i, X i ⟶ Y i))
  smul_comp X Y Z c f g := by funext i; exact Linear.smul_comp _ _ _ c (f i) (g i)
  comp_smul X Y Z f c g := by funext i; exact Linear.comp_smul _ _ _ (f i) c (g i)

def diagram (L : Type) : Family L ⥤ (Discrete L ⥤ FGModuleCat.{0} ℂ) where
  obj X := Discrete.functor X
  map f := Discrete.natTrans fun i => f i.as
  map_id _ := by ext; rfl
  map_comp _ _ := by ext; rfl

instance : (diagram L).IsEquivalence where
  faithful := ⟨fun h => funext fun i => congrArg (fun f => f.app ⟨i⟩) h⟩
  full := ⟨fun f => ⟨fun i => f.app ⟨i⟩,by ext; rfl⟩⟩
  essSurj := ⟨fun X => ⟨fun i => X.obj ⟨i⟩,⟨Discrete.natIso fun i => Iso.refl _⟩⟩⟩

scoped instance familyAbelian : Abelian (Family L) := by
  letI : HasFiniteLimits (Family L) := ⟨fun _ => Adjunction.hasLimitsOfShape_of_equivalence (diagram L)⟩
  exact abelianOfEquivalence (diagram L)

theorem homFinite [Fintype L] (X Y : Family L) : FiniteDimensional ℂ (X ⟶ Y) :=
  inferInstanceAs (FiniteDimensional ℂ (∀ i, X i ⟶ Y i))

@[simp] theorem app_zero {X Y : Family L} (i : L) :
    app (0 : X ⟶ Y) i = 0 := rfl

@[simp] theorem app_add {X Y : Family L} (f g : X ⟶ Y) (i : L) :
    app (f+g) i = app f i + app g i := rfl

@[simp] theorem app_smul {X Y : Family L} (c : ℂ) (f : X ⟶ Y) (i : L) :
    app (c • f) i = c • app f i := rfl

variable [Fintype L] [DecidableEq L] [Zero L] (D : Symbols L) (h : D.Fusion)

theorem tensorAdditive :
    letI := D.monoidal h
    MonoidalPreadditive (Family L) := by
  let := D.monoidal h
  constructor
  · intro X Y Z
    change D.tensor (𝟙 X) (0 : Y ⟶ Z) = 0
    apply pair_ext
    intros
    simp [tensor_node]
  · intro X Y Z
    change D.tensor (0 : Y ⟶ Z) (𝟙 X) = 0
    apply pair_ext
    intros
    simp [tensor_node]
  · intro X Y Z f g
    change D.tensor (𝟙 X) (f+g) = D.tensor (𝟙 X) f + D.tensor (𝟙 X) g
    apply pair_ext
    intros
    simp [tensor_node]
  · intro X Y Z f g
    change D.tensor (f+g) (𝟙 X) = D.tensor f (𝟙 X) + D.tensor g (𝟙 X)
    apply pair_ext
    intros
    simp [tensor_node]

theorem tensorLinear :
    letI := D.monoidal h
    letI := D.tensorAdditive h
    MonoidalLinear ℂ (Family L) := by
  let := D.monoidal h
  let := D.tensorAdditive h
  constructor
  · intro X Y Z c f
    change D.tensor (𝟙 X) (c • f) = c • D.tensor (𝟙 X) f
    apply pair_ext
    intros
    simp [tensor_node]
  · intro c Y Z f X
    change D.tensor (c • f) (𝟙 X) = c • D.tensor f (𝟙 X)
    apply pair_ext
    intros
    simp [tensor_node]

end
end WeylLib.Chiral.Symbols
