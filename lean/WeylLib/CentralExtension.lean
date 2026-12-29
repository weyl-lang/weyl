import WeylLib.FreeMonoidal
import WeylLib.TwistedCenter

/-! Extending the action of the braiding along a dominant tensor functor. -/
namespace WeylLib.Topo.Central
open CategoryTheory MonoidalCategory BraidedCategory
open Functor.LaxMonoidal Functor.Monoidal
noncomputable section
universe u v w t
variable {C : Type u} [Category.{v} C] [MonoidalCategory C] [BraidedCategory C]
  {D : Type w} [Category.{t} D] [MonoidalCategory D]
  (F : C ⥤ D) [F.Monoidal]

def swap (X Y : C) : F.obj X ⊗ F.obj Y ≅ F.obj Y ⊗ F.obj X :=
  μIso F X Y ≪≫ F.mapIso (β_ X Y) ≪≫ (μIso F Y X).symm

@[reassoc]
theorem swap_mu (X Y : C) :
    (swap F X Y).hom ≫ μ F Y X = μ F X Y ≫ F.map (β_ X Y).hom := by
  simp [swap]

/-- Domination is stated in split form so extension needs no choice of bases. -/
structure Presentation where
  src : D → C
  inc : ∀ U, U ⟶ F.obj (src U)
  pr : ∀ U, F.obj (src U) ⟶ U
  split : ∀ U, inc U ≫ pr U = 𝟙 U
  natural : ∀ X Y Z (f : F.obj Y ⟶ F.obj Z),
    F.obj X ◁ f ≫ (swap F X Z).hom = (swap F X Y).hom ≫ f ▷ F.obj X

namespace Presentation
attribute [reassoc] Presentation.natural
variable {F} (P : Presentation F)

def cross (X : C) (U : D) : F.obj X ⊗ U ⟶ U ⊗ F.obj X :=
  F.obj X ◁ P.inc U ≫ (swap F X (P.src U)).hom ≫ P.pr U ▷ F.obj X

@[reassoc]
theorem from_image (X Y : C) {U : D} (f : F.obj Y ⟶ U) :
    F.obj X ◁ f ≫ P.cross X U = (swap F X Y).hom ≫ f ▷ F.obj X := by
  rw [cross,← whiskerLeft_comp_assoc,P.natural_assoc,← comp_whiskerRight,
    Category.assoc,P.split,Category.comp_id]

@[reassoc]
theorem to_image (X Y : C) {U : D} (f : U ⟶ F.obj Y) :
    P.cross X U ≫ f ▷ F.obj X = F.obj X ◁ f ≫ (swap F X Y).hom := by
  rw [cross,Category.assoc,Category.assoc,← comp_whiskerRight,← P.natural,
    ← whiskerLeft_comp_assoc,← Category.assoc,P.split,Category.id_comp]

@[reassoc]
theorem cross_natural (X : C) {U V : D} (f : U ⟶ V) :
    F.obj X ◁ f ≫ P.cross X V = P.cross X U ≫ f ▷ F.obj X := by
  conv_rhs => rw [cross]
  rw [Category.assoc,Category.assoc,← comp_whiskerRight,← P.from_image,
    ← whiskerLeft_comp_assoc,← Category.assoc,P.split,Category.id_comp]

def crossIso (X : C) (U : D) : F.obj X ⊗ U ≅ U ⊗ F.obj X where
  hom := P.cross X U
  inv := P.inc U ▷ F.obj X ≫ (swap F X (P.src U)).inv ≫ F.obj X ◁ P.pr U
  hom_inv_id := by
    rw [P.to_image_assoc,Iso.hom_inv_id_assoc,← whiskerLeft_comp,P.split,whiskerLeft_id]
  inv_hom_id := by
    rw [Category.assoc,Category.assoc,P.from_image,Iso.inv_hom_id_assoc,← comp_whiskerRight,
      P.split,id_whiskerRight]

theorem on_image (X Y : C) : P.cross X (F.obj Y) = (swap F X Y).hom := by
  simpa using P.from_image X Y (𝟙 _)

theorem forward_image (X Y Z : C) :
    (α_ (F.obj X) (F.obj Y) (F.obj Z)).hom ≫ P.cross X (F.obj Y ⊗ F.obj Z) ≫
      (α_ (F.obj Y) (F.obj Z) (F.obj X)).hom =
    (swap F X Y).hom ▷ F.obj Z ≫ (α_ (F.obj Y) (F.obj X) (F.obj Z)).hom ≫
      F.obj Y ◁ (swap F X Z).hom := by
  apply (cancel_mono (F.obj Y ◁ μ F Z X ≫ μ F Y (Z ⊗ X))).mp
  simp only [Category.assoc]
  rw [← associativity F Y Z X,P.to_image_assoc,swap_mu_assoc,← associativity_assoc,
    ← F.map_comp,← F.map_comp,hexagon_forward,F.map_comp,F.map_comp,
    ← μ_natural_left_assoc,← whiskerLeft_comp_assoc,swap_mu,whiskerLeft_comp,Category.assoc,
    μ_natural_right,← associativity_assoc,← comp_whiskerRight_assoc (swap F X Y).hom,swap_mu,comp_whiskerRight,Category.assoc]

theorem forward (X : C) (U V : D) :
    (α_ (F.obj X) U V).hom ≫ P.cross X (U ⊗ V) ≫ (α_ U V (F.obj X)).hom =
    P.cross X U ▷ V ≫ (α_ U (F.obj X) V).hom ≫ U ◁ P.cross X V := by
  let f := P.pr U
  let g := P.pr V
  let : IsSplitEpi f := ⟨⟨⟨P.inc U,P.split U⟩⟩⟩
  let : IsSplitEpi g := ⟨⟨⟨P.inc V,P.split V⟩⟩⟩
  apply (cancel_epi ((tensorRight (F.obj (P.src V))).map ((tensorLeft (F.obj X)).map f) ≫ (tensorLeft (F.obj X ⊗ U)).map g)).mp
  change ((F.obj X ◁ f) ▷ F.obj (P.src V) ≫ (F.obj X ⊗ U) ◁ g) ≫ _ = ((F.obj X ◁ f) ▷ F.obj (P.src V) ≫ (F.obj X ⊗ U) ◁ g) ≫ _
  rw [Category.assoc,associator_naturality_right_assoc,associator_naturality_middle_assoc,
    ← whiskerLeft_comp_assoc,← MonoidalCategory.tensorHom_def,P.cross_natural_assoc,
    MonoidalCategory.tensorHom_def,comp_whiskerRight,Category.assoc,associator_naturality_middle,associator_naturality_left_assoc]
  rw [← Category.assoc (P.cross _ _),← Category.assoc,P.forward_image,Category.assoc,Category.assoc]
  simp only [Category.assoc]
  rw [whisker_exchange_assoc,whisker_exchange_assoc,← comp_whiskerRight_assoc,P.from_image,comp_whiskerRight,
    Category.assoc,associator_naturality_right_assoc,associator_naturality_left_assoc,
    ← whiskerLeft_comp U (F.obj X ◁ g),P.from_image,whiskerLeft_comp]

def centerObj (X : C) : Center D :=
  ⟨F.obj X, {
    β := P.crossIso X
    naturality := P.cross_natural X
    monoidal U V := by
      have h := P.forward X U V
      rw [← Category.assoc,← Iso.eq_comp_inv,← Iso.eq_inv_comp] at h
      simp only [Category.assoc] at h; exact h }⟩

theorem cross_map {X Y : C} (f : X ⟶ Y) (U : D) :
    F.map f ▷ U ≫ P.cross Y U = P.cross X U ≫ U ◁ F.map f := by
  have image (Z : C) : F.map f ▷ F.obj Z ≫ (swap F Y Z).hom =
      (swap F X Z).hom ≫ F.obj Z ◁ F.map f := by
    apply (cancel_mono (μ F Z Y)).mp
    rw [Category.assoc,Category.assoc,swap_mu,μ_natural_right,swap_mu_assoc,
      μ_natural_left_assoc,← F.map_comp,← F.map_comp,braiding_naturality_left]
  rw [cross,cross,← whisker_exchange_assoc,Category.assoc,← Category.assoc (F.map f ▷ _),image,Category.assoc,
    whisker_exchange,Category.assoc]

def lift : C ⥤ Center D where
  obj := P.centerObj
  map f := ⟨F.map f, P.cross_map f⟩
  map_id X := Center.ext _ _ (F.map_id X)
  map_comp f g := Center.ext _ _ (F.map_comp f g)

variable {E : Type*} [Category E] [MonoidalCategory E] (G : D ⥤ E) [G.Monoidal]

@[reassoc]
theorem swap_comp (X Y : C) :
    (swap (F ⋙ G) X Y).hom ≫ μ G (F.obj Y) (F.obj X) =
    μ G (F.obj X) (F.obj Y) ≫ G.map (swap F X Y).hom := by
  apply (cancel_mono (G.map (μ F Y X))).mp
  rw [Category.assoc,Category.assoc,← G.map_comp,swap_mu]
  change (swap (F ⋙ G) X Y).hom ≫ μ (F ⋙ G) Y X = _
  rw [swap_mu]
  change (μ G _ _ ≫ G.map (μ F X Y)) ≫ G.map _ = _
  rw [Category.assoc,G.map_comp]

def compose [G.IsEquivalence] : Presentation (F ⋙ G) where
  src U := P.src (G.objPreimage U)
  inc U := (G.objObjPreimageIso U).inv ≫ G.map (P.inc _)
  pr U := G.map (P.pr _) ≫ (G.objObjPreimageIso U).hom
  split U := by rw [Category.assoc,← G.map_comp_assoc,P.split,G.map_id,Category.id_comp,Iso.inv_hom_id]
  natural X Y Z f := by
    obtain ⟨g,rfl⟩ := G.map_surjective (show G.obj (F.obj Y) ⟶ G.obj (F.obj Z) from f)
    apply (cancel_mono (μ G (F.obj Z) (F.obj X))).mp
    dsimp only [Functor.comp_obj]
    rw [Category.assoc,Category.assoc,swap_comp,μ_natural_right_assoc,μ_natural_left,
      swap_comp_assoc,← G.map_comp,← G.map_comp,P.natural]

end Presentation

end
end WeylLib.Topo.Central
