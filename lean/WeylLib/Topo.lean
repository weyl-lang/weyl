import Mathlib.CategoryTheory.Preadditive.Schur
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.CategoryTheory.Abelian.Basic
import Mathlib.CategoryTheory.Monoidal.Linear
import Mathlib.CategoryTheory.Monoidal.Rigid.Basic
import Mathlib.CategoryTheory.Monoidal.CommMon_
import Mathlib.CategoryTheory.Simple
import Mathlib.Analysis.Complex.Basic

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj

universe v u

class FusionCategory (C : Type u) where
  [category : Category.{v} C]
  [abelian : Abelian C]
  [biproducts : HasFiniteBiproducts C]
  [linear : Linear ℂ C]
  [monoidal : MonoidalCategory C]
  [tensorAdditive : MonoidalPreadditive C]
  [tensorLinear : MonoidalLinear ℂ C]
  [rigid : RigidCategory C]
  homFinite : ∀ X Y : C, FiniteDimensional ℂ (X ⟶ Y)
  unitSimple : Simple (𝟙_ C)
  rank : Nat
  representative : Fin rank → C
  simple : ∀ i, Simple (representative i)
  distinct : ∀ i j, Nonempty (representative i ≅ representative j) → i = j
  decompose : ∀ X : C, ∃ (n : Nat) (f : Fin n → Fin rank),
    Nonempty (X ≅ ⨁ (fun i => representative (f i)))
  fpdim : C → ℝ
  dim_iso : ∀ {X Y}, (X ≅ Y) → fpdim X = fpdim Y
  dim_unit : fpdim (𝟙_ C) = 1
  dim_positive : ∀ i, 0 < fpdim (representative i)
  dim_sum : ∀ {n} (f : Fin n → C), fpdim (⨁ f) = ∑ i, fpdim (f i)
  dim_tensor : ∀ X Y, fpdim (X ⊗ Y) = fpdim X * fpdim Y

attribute [instance_reducible, instance] FusionCategory.category FusionCategory.abelian FusionCategory.linear
  FusionCategory.monoidal FusionCategory.rigid
attribute [instance] FusionCategory.biproducts FusionCategory.tensorAdditive FusionCategory.tensorLinear

theorem charge_selection {C : Type u} [F : FusionCategory C] {n : Nat}
    (q : Fin F.rank) (channels : Fin n → Fin F.rank) (op ket : C)
    (fusion : op ⊗ ket ≅ ⨁ (fun i => F.representative (channels i)))
    (absent : ∀ i, channels i ≠ q) (amplitude : op ⊗ ket ⟶ F.representative q) :
    amplitude = 0 := by
  have vanishes : fusion.inv ≫ amplitude = 0 := by
    apply biproduct.hom_ext'
    intro i
    rw [comp_zero]
    by_contra h
    let f := biproduct.ι (fun j => F.representative (channels j)) i ≫ fusion.inv ≫ amplitude
    letI := F.simple (channels i)
    letI := F.simple q
    haveI : IsIso f := isIso_of_hom_simple h
    exact absent i (F.distinct _ _ ⟨asIso f⟩)
  simpa using congrArg (fusion.hom ≫ ·) vanishes

class ModularCategory (C : Type u) extends FusionCategory.{v} C where
  [braided : BraidedCategory C]
  twist : 𝟭 C ≅ 𝟭 C
  balance : ∀ X Y, twist.hom.app (X ⊗ Y) =
    (twist.hom.app X ⊗ₘ twist.hom.app Y) ≫ (β_ X Y).hom ≫ (β_ Y X).hom
  dual_twist : ∀ X, twist.hom.app (Xᘁ) = (twist.hom.app X)ᘁ
  nondegenerate : ∀ X : C, Simple X →
    (∀ Y, (β_ X Y).hom ≫ (β_ Y X).hom = 𝟙 (X ⊗ Y)) → Nonempty (X ≅ 𝟙_ C)

attribute [instance_reducible, instance] ModularCategory.braided

structure LagrangianAlgebra (C : Type u) [F : FusionCategory C] [BraidedCategory C]
    extends CommMon C where
  connected : Module.finrank ℂ (𝟙_ C ⟶ X) = 1
  splitMul : X ⟶ X ⊗ X
  split_id : splitMul ≫ μ[X] = 𝟙 X
  linear_left : μ[X] ≫ splitMul = (X ◁ splitMul) ≫ (α_ X X X).inv ≫ (μ[X] ▷ X)
  linear_right : μ[X] ≫ splitMul = (splitMul ▷ X) ≫ (α_ X X X).hom ≫ (X ◁ μ[X])
  maximal : F.fpdim X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2

theorem LagrangianAlgebra.projector_idempotent {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : LagrangianAlgebra C) :
    (μ[A.X] ≫ A.splitMul) ≫ (μ[A.X] ≫ A.splitMul) = μ[A.X] ≫ A.splitMul := by
  simp [Category.assoc, ← Category.assoc A.splitMul, A.split_id]

theorem LagrangianAlgebra.slide {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : LagrangianAlgebra C) :
    (A.X ◁ A.splitMul) ≫ (α_ A.X A.X A.X).inv ≫ (μ[A.X] ▷ A.X) =
      (A.splitMul ▷ A.X) ≫ (α_ A.X A.X A.X).hom ≫ (A.X ◁ μ[A.X]) :=
  A.linear_left.symm.trans A.linear_right

theorem LagrangianAlgebra.crossing_projector {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : LagrangianAlgebra C) :
    (β_ A.X A.X).hom ≫ μ[A.X] ≫ A.splitMul = μ[A.X] ≫ A.splitMul := by
  rw [← Category.assoc, IsCommMonObj.mul_comm]

end WeylLib.Topo
