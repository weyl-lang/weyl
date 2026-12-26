import WeylLib.ModuleStructure
import WeylLib.ModularObstructions

/-!
# Necessary conditions for actual commutative separable algebras

The regular module is simple by connectedness. Consequently multiplication
by any nonzero channel onto it splits. This forces the product of any two
nonzero channels to be nonzero, without assuming a local-module trace or a
twist on the algebra.
-/

namespace WeylLib.Topo
open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj BraidedCategory
universe v u

namespace CondensableAlgebra
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

/-- A nonzero channel generates the regular module. -/
theorem generates {X : C} {f : X ⟶ A.X} (hf : f ≠ 0) :
    ∃ s : A.X ⟶ A.X ⊗ X, s ≫ A.X ◁ f ≫ μ[A.X] = 𝟙 _ := by
  let e := A.freeHom X (Mod.regular A.X)
  let h := e.symm f
  have ne : h ≠ 0 := by
    intro hz
    apply hf
    rw [← e.apply_symm_apply f, show e.symm f = 0 from hz]
    change (λ_ _).inv ≫ η[A.X] ▷ _ ≫ 0 = 0
    simp
  obtain ⟨g, hg⟩ := A.inner_inverse h
  obtain ⟨z, hz⟩ := ModuleStructure.regular_scalar A (g ≫ h)
  rw [hz, Linear.comp_smul, Category.comp_id] at hg
  have one : z = 1 := smul_left_injective ℂ ne (hg.trans (one_smul ℂ h).symm)
  rw [one, one_smul] at hz
  exact ⟨g.hom, congrArg Mod.Hom.hom hz⟩

/-- This is a nonvanishing statement about a morphism, not about each pair
of elements of the underlying vector spaces. -/
theorem channel_product {X Y : C} {f : X ⟶ A.X} {g : Y ⟶ A.X} (hf : f ≠ 0) (hg : g ≠ 0) :
    (f ⊗ₘ g) ≫ μ[A.X] ≠ 0 := by
  obtain ⟨s, hs⟩ := A.generates hf
  obtain ⟨t, ht⟩ := A.generates hg
  have assoc : (A.X ◁ f ≫ μ[A.X]) ▷ Y ≫ A.X ◁ g ≫ μ[A.X] =
      (α_ A.X X Y).hom ≫ A.X ◁ ((f ⊗ₘ g) ≫ μ[A.X]) ≫ μ[A.X] := by
    rw [comp_whiskerRight,Category.assoc,← whisker_exchange_assoc,MonObj.mul_assoc,
      associator_naturality_right_assoc,associator_naturality_middle_assoc,tensorHom_def,
      whiskerLeft_comp,whiskerLeft_comp,Category.assoc,Category.assoc]
  intro zero
  rw [zero,MonoidalPreadditive.whiskerLeft_zero,zero_comp,comp_zero] at assoc
  have idzero : 𝟙 A.X = 0 := by
    calc
      _ = t ≫ s ▷ Y ≫ (A.X ◁ f ≫ μ[A.X]) ▷ Y ≫ A.X ◁ g ≫ μ[A.X] := by
        rw [← comp_whiskerRight_assoc, hs, id_whiskerRight, Category.id_comp, ht]
      _ = 0 := by rw [assoc,comp_zero,comp_zero]
  exact A.unit_ne_zero (by rw [← Category.comp_id η[A.X],idzero,comp_zero])

/-- Braided commutativity forces trivial self-braiding when the tensor square
is simple. In particular this applies to all invertible objects. -/
theorem self_braiding {X : C} [Simple (X ⊗ X)] {f : X ⟶ A.X} (hf : f ≠ 0) :
    (β_ X X).hom = 𝟙 _ := by
  have := mono_of_ne_zero_from_simple (A.channel_product hf hf)
  apply (cancel_mono ((f ⊗ₘ f) ≫ μ[A.X])).mp
  rw [← braiding_naturality_assoc, IsCommMonObj.mul_comm, Category.id_comp]

end CondensableAlgebra
namespace BoundaryObstruction
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
  {I : Type*} (P : I → C) (v : I → ℕ)

/-- Track which simple labels the proposed multiplicities are attached to. -/
def Occurs (A : LagrangianAlgebra C) : Prop :=
  ∀ i, Module.finrank ℂ (P i ⟶ A.X) = v i

theorem vacuum {i : I} (e : P i ≅ 𝟙_ C) (bad : v i ≠ 1) :
    ¬ ∃ A : LagrangianAlgebra C, Occurs P v A := by
  rintro ⟨A, h⟩
  apply bad
  rw [← h i, (Linear.homCongr ℂ e (Iso.refl _)).finrank_eq]
  exact A.connected

/-- Dimension and connectedness need no local-module or twist hypotheses. -/
theorem dimension [Fintype I] (closed : IsAlgClosed ℂ) (p : I ≃ Fin F.rank)
    (iso : ∀ i, P i ≅ F.representative (p i)) (d : I → ℝ) (dim : ∀ i, F.fpdim (P i) = d i)
    (bad : (∑ i, (v i : ℝ) * d i) ^ 2 ≠ ∑ i, d i ^ 2) :
    ¬ ∃ A : LagrangianAlgebra C, Occurs P v A := by
  rintro ⟨A, h⟩
  apply bad
  have eq : (∑ i, (v i : ℝ) * d i) = F.fpdim A.X := by
    rw [FusionCategory.dim_by_channels closed A.X]
    apply Fintype.sum_equiv p
    intro i
    rw [← h i, ← dim i, F.dim_iso (iso i),
      (Linear.homCongr ℂ (iso i) (Iso.refl _)).finrank_eq]
  rw [eq, A.maximal]
  exact (Fintype.sum_equiv p _ _ fun i => by rw [← dim i, F.dim_iso (iso i)]).symm

/-- Nontrivial self-braiding is an unconditional obstruction when the square
is simple. This includes the fermion and semion refusals. -/
theorem statistics (i : I) (present : v i ≠ 0) (square : Simple (P i ⊗ P i))
    {z : ℂ} (crossing : (β_ (P i) (P i)).hom = z • 𝟙 _) (bad : z ≠ 1) :
    ¬ ∃ A : LagrangianAlgebra C, Occurs P v A := by
  rintro ⟨A, h⟩
  have := Module.nontrivial_of_finrank_pos (show 0 < Module.finrank ℂ (P i ⟶ A.X) by
    rw [h i]; exact Nat.pos_of_ne_zero present)
  obtain ⟨f, hf⟩ := exists_ne (0 : P i ⟶ A.X)
  have e := A.toCondensableAlgebra.self_braiding hf
  rw [crossing] at e
  exact bad (smul_left_injective ℂ (id_ne_zero (P i ⊗ P i)) (e.trans (one_smul ℂ _).symm))

end BoundaryObstruction
end WeylLib.Topo
