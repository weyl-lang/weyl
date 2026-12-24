import WeylLib.TwistedCenter
import WeylLib.Topo
import Mathlib.LinearAlgebra.Matrix.Trace

namespace WeylLib.Cohomology
open CategoryTheory CategoryTheory.Limits MonoidalCategory MonoidalPreadditive
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} {I : Type} [Fintype I] [DecidableEq I]

namespace Graded

def matrix {X Y : Graded ω} : (X ⟶ Y) →ₗ[ℂ] Matrix X.I Y.I ℂ :=
  (blocks X Y).subtype.comp ((entries X Y).addEquiv.linearEquiv ℂ).toLinearMap

variable (F : I → Graded ω)

abbrev direct : Graded ω where
  I := Σ i, (F i).I
  deg x := (F x.1).deg x.2

def inj (i : I) : F i ⟶ direct F where
  mat x (y : Σ i, (F i).I) := if (⟨i,x⟩ : Σ i, (F i).I) = y then 1 else 0
  preserves x y h := by
    by_cases e : (⟨i,x⟩ : Σ i, (F i).I) = y
    · exact congrArg (direct F).deg e
    · exact (h (ite_eq_right e)).elim

def pr (i : I) : direct F ⟶ F i where
  mat := (inj F i).mat.transpose
  preserves x y h := ((inj F i).preserves y x h).symm

theorem inj_pr (i j : I) (x : (F i).I) (y : (F j).I) :
    (inj F i ≫ pr F j).mat x y =
      if (⟨j,y⟩ : Σ i, (F i).I) = ⟨i,x⟩ then 1 else 0 := by
  change (∑ z : Σ i, (F i).I, (if (⟨i,x⟩ : Σ i, (F i).I) = z then (1:ℂ) else 0) *
    (if (⟨j,y⟩ : Σ i, (F i).I) = z then 1 else 0)) = _
  rw [Finset.sum_eq_single_of_mem (⟨i,x⟩ : Σ i, (F i).I) (Finset.mem_univ _)]
  · simp
  · intro z _ hn; simp [Ne.symm hn]

def cone : Bicone F where
  pt := direct F
  ι := inj F
  π := pr F
  ι_π i j := by
    split
    · subst j
      apply Map.ext
      intro x y
      erw [inj_pr, id_entry]
      simp [eq_comm]
    · next h =>
      apply Map.ext
      intro x y
      rw [inj_pr]
      exact ite_eq_right (fun e => h (congrArg Sigma.fst e.symm))

theorem total : ∑ i, (cone F).π i ≫ (cone F).ι i = 𝟙 (cone F).pt := by
  apply (entries _ _).injective
  apply Subtype.ext
  change matrix (∑ i, pr F i ≫ inj F i) = (1 : Matrix (direct F).I (direct F).I ℂ)
  rw [map_sum]
  ext x y
  rw [Matrix.sum_apply, Matrix.one_apply]
  change (∑ i, ∑ z : (F i).I, (if (⟨i,z⟩ : Σ i, (F i).I) = x then (1:ℂ) else 0) *
    (if (⟨i,z⟩ : Σ i, (F i).I) = y then 1 else 0)) = _
  rw [← Fintype.sum_sigma (fun z : Σ i, (F i).I => (if z = x then (1:ℂ) else 0) * (if z = y then 1 else 0))]
  simp [eq_comm]

instance : HasFiniteBiproducts (Graded ω) where
  out _ := ⟨fun f => hasBiproduct_of_total (cone f) (total f)⟩
end Graded

namespace TwistedDouble
variable {X Y : TwistedDouble ω}

def trace (X : TwistedDouble ω) : (X ⟶ X) →ₗ[ℂ] ℂ :=
  (Matrix.traceLinearMap X.1.I ℂ ℂ).comp (Graded.matrix.comp
    ((intertwiners X X).subtype.comp ((underlying X X).addEquiv.linearEquiv ℂ).toLinearMap))

theorem cyclic (f : X ⟶ Y) (g : Y ⟶ X) : trace X (f ≫ g) = trace Y (g ≫ f) :=
  Matrix.trace_mul_comm f.f.mat g.f.mat

theorem trace_id (X : TwistedDouble ω) : trace X (𝟙 X) = Fintype.card X.1.I :=
  Matrix.trace_one

section Sum
variable (F : I → TwistedDouble ω)
local notation "D" => (fun i => Sigma.fst (F i))
local notation "A" => (⨁ D)
local notation "p" => (biproduct.π D)
local notation "u" => (biproduct.ι D)

def through (V : Graded ω) : A ⊗ V ⟶ V ⊗ A :=
  ∑ i, p i ▷ V ≫ ((F i).2.β V).hom ≫ V ◁ u i

def back (V : Graded ω) : V ⊗ A ⟶ A ⊗ V :=
  ∑ i, V ◁ p i ≫ ((F i).2.β V).inv ≫ u i ▷ V

omit [DecidableEq I] in
theorem into_through (V : Graded ω) (i : I) :
    u i ▷ V ≫ through F V = ((F i).2.β V).hom ≫ V ◁ u i := by
  rw [through, Preadditive.comp_sum, Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · rw [← Category.assoc, ← comp_whiskerRight, biproduct.ι_π_self, id_whiskerRight, Category.id_comp]
  · intro j _ ne
    rw [← Category.assoc, ← comp_whiskerRight, biproduct.ι_π_ne _ (Ne.symm ne),
      zero_whiskerRight, zero_comp]

omit [DecidableEq I] in
theorem through_out (V : Graded ω) (i : I) :
    through F V ≫ V ◁ p i = p i ▷ V ≫ ((F i).2.β V).hom := by
  rw [through, Preadditive.sum_comp, Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · simp only [Category.assoc, ← whiskerLeft_comp, biproduct.ι_π_self, whiskerLeft_id, Category.comp_id]
  · intro j _ ne
    simp only [Category.assoc, ← whiskerLeft_comp, biproduct.ι_π_ne _ ne, whiskerLeft_zero, comp_zero]

def directBraid (V : Graded ω) : A ⊗ V ≅ V ⊗ A where
  hom := through F V
  inv := back F V
  hom_inv_id := by
    rw [back,Preadditive.comp_sum]
    conv => rhs; rw [← id_whiskerRight, ← biproduct.total (f := D), sum_whiskerRight]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Category.assoc,through_out,Category.assoc,Iso.hom_inv_id_assoc,comp_whiskerRight]
  inv_hom_id := by
    rw [back,Preadditive.sum_comp]
    conv => rhs; rw [← whiskerLeft_id, ← biproduct.total (f := D), whiskerLeft_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [Category.assoc,Category.assoc,into_through,Iso.inv_hom_id_assoc,whiskerLeft_comp]

omit [DecidableEq I] in
theorem sum_ext {V W : Graded ω} {a b : A ⊗ V ⟶ W}
    (h : ∀ i, u i ▷ V ≫ a = u i ▷ V ≫ b) : a = b := by
  have t : (∑ i, p i ▷ V ≫ u i ▷ V) = 𝟙 (A ⊗ V) := by
    simp only [← comp_whiskerRight, ← sum_whiskerRight, biproduct.total, id_whiskerRight]
  rw [← Category.id_comp a, ← Category.id_comp b, ← t]
  simp only [Preadditive.sum_comp, Category.assoc,h]

def direct : TwistedDouble ω := ⟨A,{
  β := directBraid F
  naturality := by
    intro V W f
    apply sum_ext F
    intro i
    change u i ▷ V ≫ A ◁ f ≫ through F W = u i ▷ V ≫ through F V ≫ f ▷ A
    rw [← Category.assoc, ← whisker_exchange, Category.assoc, into_through,
      ← Category.assoc (u i ▷ V), into_through, Category.assoc, whisker_exchange,
      ← Category.assoc, HalfBraiding.naturality, Category.assoc]
  monoidal := by
    intro V W
    apply sum_ext F
    intro i
    dsimp only [directBraid]
    rw [into_through, HalfBraiding.monoidal, associator_inv_naturality_left_assoc,
      ← Category.assoc (u i ▷ V ▷ W), ← comp_whiskerRight, into_through, comp_whiskerRight,
      Category.assoc (_ ▷ W), associator_naturality_middle_assoc,
      ← Category.assoc (V ◁ u i ▷ W), ← whiskerLeft_comp, into_through, whiskerLeft_comp,
      Category.assoc (V ◁ _), associator_inv_naturality_right]
    simp only [Category.assoc] }⟩

def cone : Bicone F where
  pt := direct F
  ι i := ⟨u i,fun V => into_through F V i⟩
  π i := ⟨p i,fun V => (through_out F V i).symm⟩
  ι_π i j := by
    split
    · subst j
      exact Center.ext _ _ (biproduct.ι_π_self D i)
    · next ne => exact Center.ext _ _ (biproduct.ι_π_ne D ne)

def forgetMap (X Y : TwistedDouble ω) : (X ⟶ Y) →ₗ[ℂ] (X.1 ⟶ Y.1) :=
  (intertwiners X Y).subtype.comp ((underlying X Y).addEquiv.linearEquiv ℂ).toLinearMap

omit [DecidableEq I] in
theorem total : ∑ i, (cone F).π i ≫ (cone F).ι i = 𝟙 (cone F).pt := by
  apply Center.ext
  change forgetMap _ _ (∑ i, (cone F).π i ≫ (cone F).ι i) = _
  rw [map_sum]
  exact biproduct.total

instance : HasFiniteBiproducts (TwistedDouble ω) where
  out _ := ⟨fun f => hasBiproduct_of_total (cone f) (total f)⟩
end Sum

end TwistedDouble
end
end WeylLib.Cohomology
