import WeylLib.CentralMonoidal
import WeylLib.FreeCentral
import WeylLib.FreeHom

namespace WeylLib.Topo.Central
open CategoryTheory MonoidalCategory BraidedCategory
open Functor.OplaxMonoidal Functor.Monoidal
noncomputable section
universe u v w t
variable {C : Type u} [Category.{v} C] [MonoidalCategory C] [BraidedCategory C]
  {D : Type w} [Category.{t} D] [MonoidalCategory D]

theorem loop_unit {E : Type*} [Category E] [MonoidalCategory E] [BraidedCategory E]
    (H : C ⥤ E) [H.Braided] (X Y : C) (f : H.obj X ⟶ H.obj (𝟙_ C)) :
    H.map ((β_ X Y).hom ≫ (β_ Y X).hom) ≫ δ H X Y ≫ f ▷ H.obj Y =
      δ H X Y ≫ f ▷ H.obj Y := by
  apply (cancel_mono (η H ▷ H.obj Y)).mp
  rw [H.map_comp,Functor.map_braiding,Functor.map_braiding]
  simp only [Category.assoc,μ_δ_assoc]
  rw [← braiding_naturality_right_assoc,← braiding_naturality_left_assoc,
    ← braiding_naturality_right,← braiding_naturality_left_assoc,
    braiding_tensorUnit_left,braiding_tensorUnit_right]
  simp

theorem pull_loop (F : C ⥤ D) [F.Monoidal] (X Y : C) (f : F.obj X ⟶ F.obj (𝟙_ C))
    {E : Type*} [Category E] [MonoidalCategory E] (G : D ⥤ E) [G.Monoidal] [G.Faithful]
    (P : Presentation (F ⋙ G))
    (a : P.lift.obj X ⟶ P.lift.obj (𝟙_ C)) (ha : G.map f = a.f) :
    F.map ((β_ X Y).hom ≫ (β_ Y X).hom) ≫ δ F X Y ≫ f ▷ F.obj Y =
      δ F X Y ≫ f ▷ F.obj Y := by
  have h := congrArg Center.Hom.f (loop_unit P.lift X Y a)
  let m := (β_ X Y).hom ≫ (β_ Y X).hom
  have de : (δ P.lift X Y).f = G.map (δ F X Y) ≫ δ G (F.obj X) (F.obj Y) := by
    apply (cancel_epi (Functor.LaxMonoidal.μ (F ⋙ G) X Y)).mp
    exact (congrArg Center.Hom.f (μ_δ P.lift X Y)).trans (μ_δ (F ⋙ G) X Y).symm
  change G.map (F.map m) ≫ (δ P.lift X Y).f ≫ a.f ▷ G.obj (F.obj Y) =
    (δ P.lift X Y).f ≫ a.f ▷ G.obj (F.obj Y) at h
  erw [de] at h
  change G.map (F.map m) ≫ (G.map (δ F X Y) ≫ δ G _ _) ≫ a.f ▷ G.obj (F.obj Y) =
    (G.map (δ F X Y) ≫ δ G _ _) ≫ a.f ▷ G.obj (F.obj Y) at h
  apply G.map_injective
  apply (cancel_mono (δ G (F.obj (𝟙_ C)) (F.obj Y))).mp
  erw [← ha,Category.assoc,δ_natural_left] at h
  simp only [G.map_comp,Category.assoc]
  exact h

end
end WeylLib.Topo.Central

namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory MonoidalCategory
open Functor.OplaxMonoidal
noncomputable section
universe u v
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)
local instance : A.free.Monoidal := A.freeMonoidal

theorem insert_natural {M N : A.Modules} (f : M ⟶ N) (Y : C) :
    A.insertUnit M Y ≫ (f ▷ A.freeObj Y).hom = f.hom ▷ Y ≫ A.insertUnit N Y := by
  unfold insertUnit
  erw [Category.assoc,A.quotient_right,whisker_exchange_assoc]

theorem detect (X Y : C) [Simple X] (f : A.freeObj X ⟶ A.freeObj (𝟙_ C)) (hf : f ≠ 0)
    (m : X ⊗ Y ⟶ X ⊗ Y)
    (h : A.free.map m ≫ δ A.free X Y ≫ f ▷ A.free.obj Y = δ A.free X Y ≫ f ▷ A.free.obj Y) :
    m = 𝟙 _ := by
  have ne : A.generate X ≫ f.hom ≠ 0 := by
    intro z
    apply hf
    apply (A.freeHomLinear X (A.freeObj (𝟙_ C))).injective
    rw [map_zero]
    unfold generate at z
    erw [Category.assoc] at z
    exact z
  have := mono_of_ne_zero_from_simple ne
  obtain ⟨s,hs⟩ := FusionCategory.mono_retraction (A.generate X ≫ f.hom)
  let : IsSplitMono (A.generate X ≫ f.hom) := ⟨⟨⟨s,hs⟩⟩⟩
  apply (cancel_mono ((tensorRight Y).map (A.generate X ≫ f.hom))).mp
  let := A.insertUnit_iso (A.freeObj (𝟙_ C)) Y
  apply (cancel_mono (A.insertUnit (A.freeObj (𝟙_ C)) Y)).mp
  have gen : A.generate (X ⊗ Y) ≫ (A.constrain X Y).hom =
      A.generate X ▷ Y ≫ A.insertUnit (A.freeObj X) Y := by
    erw [A.constrain_eq]
    unfold generate
    erw [Category.assoc,associator_inv_naturality_left_assoc,
      leftUnitor_tensor_inv,Category.assoc,Iso.hom_inv_id_assoc,comp_whiskerRight,Category.assoc]
  have nat : A.generate (X ⊗ Y) ≫ (A.free.map m).hom = m ≫ A.generate (X ⊗ Y) := by
    rw [← A.adjunction_unit]
    exact (A.adjunction.unit.naturality m).symm
  have de : δ A.free X Y = A.constrain X Y := A.delta X Y
  erw [de] at h
  have t := congrArg (fun k => A.generate (X ⊗ Y) ≫ Mod.Hom.hom k) h
  erw [Mod.comp_hom',Mod.comp_hom',← Category.assoc,nat,Category.assoc,
    ← Category.assoc (A.generate (X ⊗ Y)),gen,Category.assoc,A.insert_natural,
    ← comp_whiskerRight_assoc] at t
  rw [Category.id_comp,Category.assoc]
  exact t
end
end WeylLib.Topo.CondensableAlgebra
