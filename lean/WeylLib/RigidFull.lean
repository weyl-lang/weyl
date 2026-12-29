import WeylLib.Topo
namespace WeylLib.Topo.FusionCategory
open CategoryTheory MonoidalCategory
open Functor.Monoidal Functor.OplaxMonoidal
noncomputable section
universe u v
variable {C : Type u} [FusionCategory.{v} C] (F : C ⥤ C) [F.Monoidal]
local notation "m" => Functor.LaxMonoidal.μ F

def bend (X Y : C) : X ⟶ Y ⊗ Yᘁ ⊗ X :=
  (λ_ X).inv ≫ η_ Y Yᘁ ▷ X ≫ (α_ _ _ _).hom

def chain (X Y : C) : F.obj X ⟶ F.obj Y ⊗ F.obj Yᘁ ⊗ F.obj X :=
  F.map (bend X Y) ≫ δ F Y (Yᘁ ⊗ X) ≫ F.obj Y ◁ δ F Yᘁ X

theorem chain_eq (X Y : C) :
    chain F X Y = (λ_ (F.obj X)).inv ≫
      (Functor.LaxMonoidal.ε F ≫ F.map (η_ Y Yᘁ) ≫ δ F Y Yᘁ) ▷ F.obj X ≫ (α_ _ _ _).hom := by
  rw [chain,bend,F.map_comp,F.map_comp,Category.assoc,Category.assoc,← associativity,
    ← δ_natural_left_assoc,comp_whiskerRight,comp_whiskerRight]
  simp only [Category.assoc]
  rw [← cancel_epi (λ_ (F.obj X)).hom,Iso.hom_inv_id_assoc,Functor.LaxMonoidal.left_unitality]
  simp only [Category.assoc,← F.map_comp_assoc,Iso.hom_inv_id,F.map_id,Category.id_comp,μ_δ_assoc]

theorem chain_nat {X Y : C} (a : F.obj X ⟶ F.obj Y) :
    chain F X Y ≫ F.obj Y ◁ F.obj Yᘁ ◁ a = a ≫ chain F Y Y := by
  rw [chain_eq,chain_eq,Category.assoc,Category.assoc,← associator_naturality_right,
    ← whisker_exchange_assoc,leftUnitor_inv_naturality_assoc]

theorem full_of_unit (all : ∀ X, Function.Surjective
    (F.map : (X ⟶ 𝟙_ C) → (F.obj X ⟶ F.obj (𝟙_ C)))) : F.Full where
  map_surjective {X Y} a := by
    obtain ⟨g,h⟩ := all (Yᘁ ⊗ X) (δ F Yᘁ X ≫ F.obj Yᘁ ◁ a ≫ m Yᘁ Y ≫ F.map (ε_ Y Yᘁ))
    refine ⟨bend X Y ≫ Y ◁ g ≫ (ρ_ Y).hom,?_⟩
    have r {U V : C} (f : U ⟶ V) :
        F.map (Y ◁ f) = δ F Y U ≫ F.obj Y ◁ F.map f ≫ m Y V := by
      rw [Functor.LaxMonoidal.μ_natural_right,δ_μ_assoc]
    rw [F.map_comp,F.map_comp,r,h,whiskerLeft_comp,whiskerLeft_comp]
    simp only [Category.assoc]
    rw [← Category.assoc (F.obj Y ◁ δ F Yᘁ X),
      ← Category.assoc (δ F Y _),← Category.assoc,← Category.assoc]
    have eq := chain_nat F a
    unfold chain at eq
    simp only [Category.assoc] at eq
    rw [Category.assoc,Category.assoc,Category.assoc]
    simp only [← Category.assoc] at eq ⊢
    rw [eq]
    simp only [Category.assoc,← whiskerLeft_comp_assoc,δ_μ_assoc,
      Functor.LaxMonoidal.μ_natural_right_assoc,← F.map_comp,bend]
    rw [← Category.assoc (α_ _ _ _).hom,← Category.assoc _ _ (ρ_ Y).hom,ExactPairing.evaluation_coevaluation]
    simp
end
end WeylLib.Topo.FusionCategory
