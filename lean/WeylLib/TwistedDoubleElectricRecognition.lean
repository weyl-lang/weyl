import WeylLib.TwistedDoubleLagrangianEquiv
import WeylLib.TwistedDoubleDualityElectric

/-! Recognizing the electric algebra from the free module functor. -/
open CategoryTheory MonoidalCategory
open scoped MonObj
noncomputable section
namespace WeylLib.Topo.CondensableAlgebra
universe u v

/-- A unital map from a connected separable algebra to a nonzero algebra
is injective. Restrict scalars and split its image in the regular module. -/
theorem mono_of_unit_ne_zero {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
    (A : CondensableAlgebra C) {B : C} [MonObj B] (f : A.X ⟶ B) [IsMonHom f]
    (h : η[B] ≠ 0) : Mono f := by
  let M := (Mod.comap (D := C) f).obj (Mod.regular B)
  let g : Mod.regular A.X ⟶ M := {
    hom := f
    isModHom := ⟨by
      change μ[A.X] ≫ f = A.X ◁ f ≫ f ▷ B ≫ μ[B]
      rw [IsMonHom.mul_hom, tensorHom_def',Category.assoc]⟩ }
  have ne : g ≠ 0 := by
    intro eq
    have z : f = 0 := congrArg Mod.Hom.hom eq
    exact h ((IsMonHom.one_hom f).symm.trans (by rw [z,Limits.comp_zero]))
  obtain ⟨r,hr⟩ := A.inner_inverse g
  obtain ⟨z,hz⟩ := ModuleStructure.regular_scalar A (g ≫ r)
  rw [← Category.assoc,hz,Linear.smul_comp,Category.id_comp] at hr
  have one : z = 1 := smul_left_injective ℂ ne (hr.trans (one_smul ℂ g).symm)
  rw [one,one_smul] at hz
  have s : f ≫ r.hom = 𝟙 A.X := congrArg Mod.Hom.hom hz
  refine ⟨fun u v eq => ?_⟩
  have t := congrArg (· ≫ r.hom) eq
  erw [Category.assoc,Category.assoc,s,Category.comp_id,Category.comp_id] at t
  exact t

end WeylLib.Topo.CondensableAlgebra

namespace WeylLib.Cohomology.TwistedDouble
open Topo Graded Twist
open scoped WeylLib.Topo.CondensableAlgebra
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : LagrangianAlgebra (TwistedDouble ω))

attribute [local instance] FusionCategory.homFinite

/-- The underlying regular representation determines the algebra among
connected separable commutative algebras in the center. -/
theorem Electric.recognize (e : A.X ≅ Electric.bulk ω) :
    Nonempty (Mon.mk A.X ≅ Mon.mk (Electric.algebra ω).X) := by
  have flat := Stabilizer.Charge.of_iso (X := Electric.bulk ω)
    (fun q : Unit × G => Electric.neutral q.2) e.symm
  have : Nonempty A.X.1.I := by
    by_contra empty
    apply A.unit_ne_zero
    exact Center.ext _ _ (Map.ext fun _ j => (empty ⟨j⟩).elim)
  obtain ⟨f,hf⟩ := Electric.exists_hom A.X flat
  have : Mono f := A.mono_of_unit_ne_zero f (Electric.algebra ω).unit_ne_zero
  let v := f ≫ e.inv
  have inj : Function.Injective (Linear.rightComp ℂ A.X v) := fun _ _ h => (cancel_mono v).mp h
  obtain ⟨s,hs⟩ := (LinearMap.injective_iff_surjective.mp inj) (𝟙 _)
  have : IsSplitEpi v := ⟨⟨⟨s,hs⟩⟩⟩
  have : IsIso v := isIso_of_mono_of_isSplitEpi v
  have iso : IsIso f := by
    rw [show f = v ≫ e.hom by simp [v]]
    infer_instance
  exact ⟨Mon.mkIso (M := Mon.mk A.X) (N := Mon.mk (Electric.algebra ω).X)
    (@asIso _ _ _ _ f iso) (IsMonHom.one_hom f) (IsMonHom.mul_hom f)⟩

private theorem mapped_rank {C D : Type*} [Category C] [Category D]
    [Preadditive C] [Preadditive D] [Linear ℂ C] [Linear ℂ D]
    (F : C ⥤ D) [F.IsEquivalence] [F.Additive] [F.Linear ℂ] (X Y : C) :
    Module.finrank ℂ (X ⟶ Y) = Module.finrank ℂ (F.obj X ⟶ F.obj Y) :=
  (LinearEquiv.ofBijective (F.mapLinearMap ℂ) ⟨F.map_injective,F.map_surjective⟩).finrank_eq

/-- When the free module functor lifts to a braided equivalence of centers,
the image of the algebra is forced. Only objectwise comparisons are needed. -/
theorem electric_of_free_lift
    (Φ : A.Modules ⥤ Graded ω) [Φ.IsEquivalence] [Φ.Additive] [Φ.Linear ℂ]
    (unit : Φ.obj (Mod.regular A.X) ≅ 𝟙_ (Graded ω))
    (H : TwistedDouble ω ⥤ TwistedDouble ω) [H.Braided] [H.IsEquivalence]
    [H.Additive] [H.Linear ℂ]
    (lift : ∀ X, Nonempty (Φ.obj (A.freeObj X) ≅ (H.obj X).1)) :
    Nonempty (H.mapMon.obj (Mon.mk A.X) ≅ Mon.mk (Electric.algebra ω).X) := by
  apply Electric.recognize (Electric.push H A)
  apply Nonempty.some
  apply Electric.iso_of_multiplicities
  intro i
  let Y := FusionCategory.representative (C := TwistedDouble ω) i
  let X := H.objPreimage Y
  let u : H.obj X ≅ Y := H.objObjPreimageIso Y
  change Module.finrank ℂ (Y ⟶ H.obj A.X) = Module.finrank ℂ (Y ⟶ Electric.bulk ω)
  rw [← (Linear.homCongr ℂ u (Iso.refl (H.obj A.X))).finrank_eq,
    ← (Linear.homCongr ℂ u (Iso.refl (Electric.bulk ω))).finrank_eq,
    ← mapped_rank H X A.X]
  exact (A.freeHomLinear X (Mod.regular A.X)).finrank_eq.symm.trans
    ((mapped_rank Φ (A.freeObj X) (Mod.regular A.X)).trans
      ((Linear.homCongr ℂ (lift X).some unit).finrank_eq.trans
        (Induction.homEquiv (H.obj X) (𝟙_ (Graded ω))).finrank_eq.symm))

end WeylLib.Cohomology.TwistedDouble
end
