import WeylLib.CondensableTransportTensor

/-! Coherence for transport on the category of boundary modules. -/
namespace WeylLib.Topo.CondensableAlgebra.Transport
open CategoryTheory MonoidalCategory
open scoped MonObj
open Functor.LaxMonoidal
noncomputable section
universe v u
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
  {A B : CondensableAlgebra C} (F : C ⥤ C) [F.Braided] [F.IsEquivalence]
  (e : Mon.mk B.X ≅ F.mapMon.obj (Mon.mk A.X))


def unitIso : 𝟙_ B.Modules ≅ (functor F e).obj (𝟙_ A.Modules) := by
  let f : 𝟙_ B.Modules ⟶ (functor F e).obj (𝟙_ A.Modules) := Mod.Hom.mk' (base F e).hom (by
    change μ[B.X] ≫ (base F e).hom = B.X ◁ (base F e).hom ≫ action F e μ[A.X]
    rw [action,tensor_hom,Category.assoc,← Category.assoc,← tensorHom_def']
    exact IsMonHom.mul_hom e.hom.hom)
  letI := B.underlying_iso f (show IsIso (base F e).hom by infer_instance)
  exact asIso f

@[reassoc]
theorem tensor_factor (M N : A.Modules) :
    B.quotient ((functor F e).obj M) ((functor F e).obj N) ≫ (tensorIso F e M N).hom.hom =
    comparison F e M N := factor F e M N

theorem comparison_assoc (M N K : A.Modules) :
    comparison F e M N ▷ ((functor F e).obj K).X ≫ comparison F e (M ⊗ N) K ≫
      ((functor F e).map (α_ M N K).hom).hom =
    (α_ ((functor F e).obj M).X ((functor F e).obj N).X ((functor F e).obj K).X).hom ≫
      ((functor F e).obj M).X ◁ comparison F e N K ≫ comparison F e M (N ⊗ K) := by
  let := A.forgetLax
  exact associativity (Mod.forget (D := C) A.X ⋙ F) M N K

private theorem post {C : Type*} [Category C] {X Y Z U W : C}
    {f : X ⟶ Y} {g : Y ⟶ Z} {p : X ⟶ U} {r : U ⟶ Z}
    (e : f ≫ g = p ≫ r) (k : Z ⟶ W) : f ≫ g ≫ k = p ≫ r ≫ k := by
  rw [← Category.assoc,e,Category.assoc]

private theorem post₃ {C : Type*} [Category C] {X Y Z U V W P : C}
    {f : X ⟶ Y} {g : Y ⟶ Z} {h : Z ⟶ W} {p : X ⟶ U} {r : U ⟶ V} {s : V ⟶ W}
    (e : f ≫ g ≫ h = p ≫ r ≫ s) (k : W ⟶ P) :
    f ≫ g ≫ h ≫ k = p ≫ r ≫ s ≫ k := by
  simpa only [Category.assoc] using congrArg (· ≫ k) e

theorem factorPost (M N : A.Modules) {Z : C} (k : ((functor F e).obj (M ⊗ N)).X ⟶ Z) :
    B.quotient ((functor F e).obj M) ((functor F e).obj N) ≫ (tensorIso F e M N).hom.hom ≫ k =
    comparison F e M N ≫ k := by erw [← Category.assoc,tensor_factor]

set_option maxHeartbeats 600000 in
def core : (functor F e).CoreMonoidal where
  εIso := unitIso F e
  μIso := tensorIso F e
  μIso_hom_natural_left {M N} f K := by
    apply Mod.Hom.ext
    let _ := quotient_epi ((functor F e).obj M) ((functor F e).obj K)
    apply (cancel_epi (B.quotient ((functor F e).obj M) ((functor F e).obj K))).mp
    erw [Mod.comp_hom',Mod.comp_hom',post (B.quotient_right _ _) _,tensor_factor,factorPost]
    let := A.forgetLax
    exact μ_natural_left (Mod.forget (D := C) A.X ⋙ F) f K
  μIso_hom_natural_right {M N} K f := by
    apply Mod.Hom.ext
    let _ := quotient_epi ((functor F e).obj K) ((functor F e).obj M)
    apply (cancel_epi (B.quotient ((functor F e).obj K) ((functor F e).obj M))).mp
    erw [Mod.comp_hom',Mod.comp_hom',post (B.quotient_left _ _) _,tensor_factor,factorPost]
    let := A.forgetLax
    exact μ_natural_right (Mod.forget (D := C) A.X ⋙ F) K f
  associativity M N K := by
    apply Mod.Hom.ext
    let U := (functor F e).obj M
    let V := (functor F e).obj N
    let W := (functor F e).obj K
    let _ := quotient_epi (U ⊗ V) W
    let _ := quotient_epi U V
    let _ := map_epi (tensorRight W.X) (B.quotient U V)
    apply (cancel_epi (B.quotient (U ⊗ V) W)).mp
    apply (cancel_epi ((tensorRight W.X).map (B.quotient U V))).mp
    change B.quotient U V ▷ W.X ≫ B.quotient (U ⊗ V) W ≫
      ((tensorIso F e M N).hom ▷ W).hom ≫ (tensorIso F e (M ⊗ N) K).hom.hom ≫
      ((functor F e).map (α_ M N K).hom).hom =
      B.quotient U V ▷ W.X ≫ B.quotient (U ⊗ V) W ≫
      (α_ U V W).hom.hom ≫ (U ◁ (tensorIso F e N K).hom).hom ≫
      (tensorIso F e M (N ⊗ K)).hom.hom
    have lhs := post (B.quotient_right (tensorIso F e M N).hom W)
      ((tensorIso F e (M ⊗ N) K).hom.hom ≫ ((functor F e).map (α_ M N K).hom).hom)
    have rhs := post₃ (B.quotient_assoc U V W) ((U ◁ (tensorIso F e N K).hom).hom ≫
      (tensorIso F e M (N ⊗ K)).hom.hom)
    refine (congrArg (B.quotient U V ▷ W.X ≫ ·) lhs).trans (Eq.trans ?_ rhs.symm)
    have mid := post (B.quotient_left U (tensorIso F e N K).hom) (tensorIso F e M (N ⊗ K)).hom.hom
    erw [← comp_whiskerRight_assoc,mid,tensor_factor,factorPost,tensor_factor,
      ← whiskerLeft_comp_assoc,tensor_factor]
    exact comparison_assoc F e M N K
  left_unitality M := by
    apply Mod.Hom.ext
    let _ := quotient_epi (𝟙_ B.Modules) ((functor F e).obj M)
    apply (cancel_epi (B.quotient (𝟙_ B.Modules) ((functor F e).obj M))).mp
    change B.quotient _ _ ≫ (λ_ ((functor F e).obj M)).hom.hom = B.quotient _ _ ≫
      ((unitIso F e).hom ▷ (functor F e).obj M).hom ≫ (tensorIso F e _ _).hom.hom ≫
      ((functor F e).map (λ_ M).hom).hom
    erw [B.quotient_leftUnit,post (B.quotient_right _ _) _,factorPost]
    change action F e M.mod.smul = (base F e).hom ▷ F.obj M.X ≫
      («μ» F A.X M.X ≫ F.map (A.quotient (𝟙_ A.Modules) M)) ≫ F.map (λ_ M).hom.hom
    erw [Category.assoc,← F.map_comp,A.quotient_leftUnit,action,tensor_hom,Category.assoc]
  right_unitality M := by
    apply Mod.Hom.ext
    let _ := quotient_epi ((functor F e).obj M) (𝟙_ B.Modules)
    apply (cancel_epi (B.quotient ((functor F e).obj M) (𝟙_ B.Modules))).mp
    change B.quotient _ _ ≫ (ρ_ ((functor F e).obj M)).hom.hom = B.quotient _ _ ≫
      ((functor F e).obj M ◁ (unitIso F e).hom).hom ≫ (tensorIso F e _ _).hom.hom ≫
      ((functor F e).map (ρ_ M).hom).hom
    erw [B.quotient_rightUnit,post (B.quotient_left _ _) _,factorPost,right]
    change _ = F.obj M.X ◁ (base F e).hom ≫
      («μ» F M.X A.X ≫ F.map (A.quotient M (𝟙_ A.Modules))) ≫ F.map (ρ_ M).hom.hom
    erw [Category.assoc,← F.map_comp,A.quotient_rightUnit]

end
end WeylLib.Topo.CondensableAlgebra.Transport
