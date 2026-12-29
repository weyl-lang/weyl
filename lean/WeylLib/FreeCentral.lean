import WeylLib.CentralExtension
namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory MonoidalCategory BraidedCategory Central
open Functor.LaxMonoidal Functor.OplaxMonoidal Functor.Monoidal
noncomputable section
universe u v
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)
local instance : A.free.Monoidal := A.freeMonoidal

theorem constrain_swap (X Y : C) : A.constrain X Y ≫ (swap A.free X Y).hom =
    A.free.map (β_ X Y).hom ≫ A.constrain Y X := by
  have d (U V : C) : δ A.free U V = A.constrain U V := A.delta U V
  rw [← d,← d]
  simp [swap]
  exact (μIso A.free X Y).inv_hom_id_assoc _

theorem insert_swap (X Y : C) :
    A.insertUnit (A.freeObj X) Y ≫ (swap A.free X Y).hom.hom =
    (α_ A.X X Y).hom ≫ A.X ◁ (β_ X Y).hom ≫ (α_ A.X Y X).inv ≫
      A.insertUnit (A.freeObj Y) X := by
  have h := A.constrain_swap X Y
  have t := congrArg Mod.Hom.hom h
  erw [Mod.comp_hom',Mod.comp_hom' (A.free.map (β_ X Y).hom),A.constrain_eq,A.constrain_eq,Category.assoc] at t
  apply (cancel_epi (α_ A.X X Y).inv).mp
  erw [Iso.inv_hom_id_assoc]
  exact t

theorem cross_generator (X Y : C) :
    A.generate X ▷ (A.X ⊗ Y) ≫ A.quotient (A.freeObj X) (A.freeObj Y) ≫
      (swap A.free X Y).hom.hom =
    (β_ X (A.X ⊗ Y)).hom ≫ A.insertUnit (A.freeObj Y) X := by
  have unit : A.generate X ▷ A.X ≫ A.rightAction (A.freeObj X) = (β_ X A.X).hom := by
    unfold rightAction
    erw [braiding_naturality_left_assoc,A.left_generated,Category.comp_id]
  erw [← A.absorb_insert,Category.assoc,A.insert_swap,absorb]
  erw [Category.assoc,associator_inv_naturality_left_assoc,← comp_whiskerRight_assoc,
    unit,braiding_tensor_right_hom]
  simp only [Category.assoc]
  rfl

theorem swap_natural (X Y Z : C) (f : A.freeObj Y ⟶ A.freeObj Z) :
    A.freeObj X ◁ f ≫ (swap A.free X Z).hom =
      (swap A.free X Y).hom ≫ f ▷ A.freeObj X := by
  have gen (U V : C) : A.generate (U ⊗ V) ≫ (A.constrain U V).hom =
      (A.generate U ⊗ₘ A.generate V) ≫ A.quotient (A.freeObj U) (A.freeObj V) := by
    unfold generate
    erw [Category.assoc]
    exact (A.freeHom (U ⊗ V) (A.freeObj U ⊗ A.freeObj V)).apply_symm_apply ((A.generate U ⊗ₘ A.generate V) ≫ A.quotient (A.freeObj U) (A.freeObj V))
  have nat : A.generate (X ⊗ Y) ≫ (A.free.map (β_ X Y).hom).hom =
      (β_ X Y).hom ≫ A.generate (Y ⊗ X) := by
    rw [← A.adjunction_unit,← A.adjunction_unit]
    exact (A.adjunction.unit.naturality _).symm
  let _ := A.comparison_iso X Y
  apply (cancel_epi (A.constrain X Y)).mp
  have t := A.constrain_swap X Y
  erw [← Category.assoc (A.constrain X Y) (swap A.free X Y).hom,t,Category.assoc]
  apply (A.freeHom (X ⊗ Y) (A.freeObj Z ⊗ A.freeObj X)).injective
  change (λ_ (X ⊗ Y)).inv ≫ _ ≫ _ = (λ_ (X ⊗ Y)).inv ≫ _ ≫ _
  erw [← Category.assoc,← Category.assoc (λ_ (X ⊗ Y)).inv]
  change A.generate (X ⊗ Y) ≫ _ = A.generate (X ⊗ Y) ≫ _
  erw [Mod.comp_hom',Mod.comp_hom' (A.freeObj X ◁ f),Mod.comp_hom' (A.free.map (β_ X Y).hom),Mod.comp_hom' (A.constrain Y X),
    ← Category.assoc,gen,Category.assoc,← Category.assoc (A.quotient _ _),A.quotient_left,Category.assoc,
    ← Category.assoc (A.generate _ ⊗ₘ _),tensorHom_comp_whiskerLeft,
    ← Category.assoc (A.generate (X ⊗ Y)) _ _,nat,Category.assoc (β_ X Y).hom,
    ← Category.assoc (A.generate (Y ⊗ X)),gen,Category.assoc (A.generate Y ⊗ₘ A.generate X),A.quotient_right,
    ← Category.assoc (A.generate Y ⊗ₘ A.generate X),tensorHom_comp_whiskerRight]
  erw [MonoidalCategory.tensorHom_def',Category.assoc,A.cross_generator,braiding_naturality_right_assoc,
    MonoidalCategory.tensorHom_def,Category.assoc]
  erw [Category.assoc _ _ (A.quotient (A.freeObj Z) (A.freeObj X))]
  rfl

def presentation : Presentation A.free where
  src M := M.X
  inc M := A.liftAction M
  pr M := A.extend M.X M (𝟙 _)
  split M := by
    apply Mod.Hom.ext
    change A.sectionMap M ≫ A.X ◁ 𝟙 M.X ≫ M.mod.smul = 𝟙 M.X
    rw [whiskerLeft_id,Category.id_comp,A.section_action]
  natural := A.swap_natural
end
end WeylLib.Topo.CondensableAlgebra
