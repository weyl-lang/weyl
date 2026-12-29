import WeylLib.CentralExtension
namespace WeylLib.Topo.Central.Presentation
open CategoryTheory MonoidalCategory BraidedCategory
open Functor.LaxMonoidal Functor.Monoidal
noncomputable section
universe u v w t
variable {C : Type u} [Category.{v} C] [MonoidalCategory C] [BraidedCategory C]
  {D : Type w} [Category.{t} D] [MonoidalCategory D]
  {F : C ⥤ D} [F.Monoidal] (P : Presentation F)

theorem check {X Y : Center D} (f : X.1 ⟶ Y.1)
    (h : ∀ Z, f ▷ F.obj Z ≫ (Y.2.β (F.obj Z)).hom =
      (X.2.β (F.obj Z)).hom ≫ F.obj Z ◁ f) (U : D) (R : Presentation F) :
    f ▷ U ≫ (Y.2.β U).hom = (X.2.β U).hom ≫ U ◁ f := by
  let g := R.pr U
  let : IsSplitEpi g := ⟨⟨⟨R.inc U,R.split U⟩⟩⟩
  apply (cancel_epi ((tensorLeft X.1).map g)).mp
  change X.1 ◁ g ≫ _ = X.1 ◁ g ≫ _
  rw [whisker_exchange_assoc,Y.2.naturality,← Category.assoc,h,Category.assoc,
    X.2.naturality_assoc,whisker_exchange]

theorem tensor_on_image (X Y Z : C) :
    μ F X Y ▷ F.obj Z ≫ (swap F (X ⊗ Y) Z).hom =
    (α_ (F.obj X) (F.obj Y) (F.obj Z)).hom ≫ F.obj X ◁ (swap F Y Z).hom ≫
      (α_ (F.obj X) (F.obj Z) (F.obj Y)).inv ≫ (swap F X Z).hom ▷ F.obj Y ≫
      (α_ (F.obj Z) (F.obj X) (F.obj Y)).hom ≫ F.obj Z ◁ μ F X Y := by
  apply (cancel_mono (μ F Z (X ⊗ Y))).mp
  simp only [Category.assoc]
  rw [swap_mu,← associativity,← comp_whiskerRight_assoc,swap_mu,comp_whiskerRight,
    Category.assoc,μ_natural_left_assoc,← associativity_inv_assoc,
    ← whiskerLeft_comp_assoc,swap_mu,whiskerLeft_comp,Category.assoc,μ_natural_right_assoc,
    ← associativity_assoc,braiding_tensor_left_hom]
  simp only [F.map_comp]

theorem unit_on_image (X : C) :
    ε F ▷ F.obj X ≫ (swap F (𝟙_ C) X).hom =
      ((λ_ (F.obj X)).hom ≫ (ρ_ (F.obj X)).inv) ≫ F.obj X ◁ ε F := by
  apply (cancel_mono (μ F X (𝟙_ C) ≫ F.map (ρ_ X).hom)).mp
  simp only [Category.assoc]
  rw [swap_mu_assoc,← F.map_comp,braiding_tensorUnit_left,Category.assoc,
    Iso.inv_hom_id,Category.comp_id,← right_unitality,Iso.inv_hom_id,
    Category.comp_id,← left_unitality]
def unitIso : 𝟙_ (Center D) ≅ P.lift.obj (𝟙_ C) := by
  let f : 𝟙_ (Center D) ⟶ P.lift.obj (𝟙_ C) :=
    ⟨ε F, fun U => check (X := 𝟙_ (Center D)) (Y := P.lift.obj (𝟙_ C)) (ε F) (fun Z => by
      change ε F ▷ F.obj Z ≫ P.cross _ _ = _
      rw [P.on_image]
      exact unit_on_image Z) U P⟩
  letI : IsIso f.f := inferInstanceAs (IsIso (ε F))
  exact Center.isoMk f

def tensorIso (X Y : C) : P.lift.obj X ⊗ P.lift.obj Y ≅ P.lift.obj (X ⊗ Y) := by
  let f : P.lift.obj X ⊗ P.lift.obj Y ⟶ P.lift.obj (X ⊗ Y) :=
    ⟨μ F X Y, fun U => check (X := P.lift.obj X ⊗ P.lift.obj Y)
      (Y := P.lift.obj (X ⊗ Y)) (μ F X Y) (fun Z => by
        change μ F X Y ▷ F.obj Z ≫ P.cross (X ⊗ Y) (F.obj Z) =
          ((α_ (F.obj X) (F.obj Y) (F.obj Z)).hom ≫ F.obj X ◁ P.cross Y (F.obj Z) ≫
          (α_ (F.obj X) (F.obj Z) (F.obj Y)).inv ≫ P.cross X (F.obj Z) ▷ F.obj Y ≫
          (α_ (F.obj Z) (F.obj X) (F.obj Y)).hom) ≫ F.obj Z ◁ μ F X Y
        rw [P.on_image,P.on_image,P.on_image]
        simp only [Category.assoc]
        exact tensor_on_image X Y Z) U P⟩
  letI : IsIso f.f := inferInstanceAs (IsIso (μ F X Y))
  exact Center.isoMk f

def core : P.lift.CoreMonoidal where
  εIso := P.unitIso
  μIso := P.tensorIso
  μIso_hom_natural_left f K := Center.ext _ _ (μ_natural_left F f K)
  μIso_hom_natural_right K f := Center.ext _ _ (μ_natural_right F K f)
  associativity X Y Z := Center.ext _ _ (associativity F X Y Z)
  left_unitality X := Center.ext _ _ (left_unitality F X)
  right_unitality X := Center.ext _ _ (right_unitality F X)

instance : P.lift.Monoidal := P.core.toMonoidal

instance : P.lift.Braided where
  braided X Y := by
    apply Center.ext
    change μ F X Y ≫ F.map (β_ X Y).hom = P.cross X (F.obj Y) ≫ μ F Y X
    rw [P.on_image,swap_mu]

end
end WeylLib.Topo.Central.Presentation
