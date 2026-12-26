import WeylLib.ChiralMonoidal

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] (D : Symbols L)

def cross (R : Crossing L ℂ) (X Y : Family L) : D.pair X Y ⟶ D.pair Y X :=
  D.liftPair fun a b c => R a b c • (D.node Y X b a c).flip

variable [Zero L] (B : Crossing L ℂ)

structure BraidLaw : Prop extends D.Fusion where
  commute : ∀ a b c, D.N a b c = D.N b a c
  inverse : ∀ a b c, D.R a b c * B a b c = D.line a b c
  hex : D.Hexagon D.F D.R
  revHex : D.Hexagon D.F (Function.swap B)

variable {D B} (h : D.BraidLaw B)
include h

theorem BraidLaw.cross_node (R : Crossing L ℂ) (X Y : Family L) (a b c : L)
    (x : X a) (y : Y b) :
    app (D.cross R X Y) c (D.node X Y a b c x y) =
      R a b c • D.node Y X b a c y x := by
  cases he : D.N a b c
  · have hb := (h.commute b a c).trans he
    simp [node_false _ _ _ _ _ _ he,node_false _ _ _ _ _ _ hb]
  · rw [cross,liftPair_node _ _ _ _ _ he]
    rfl

theorem BraidLaw.naturality {X Y X' Y' : Family L} (f : X ⟶ X') (g : Y ⟶ Y') :
    D.tensor f g ≫ D.cross D.R X' Y' = D.cross D.R X Y ≫ D.tensor g f := by
  apply pair_ext
  intros
  simp only [app_comp,tensor_node,h.cross_node,map_smul]

def BraidLaw.iso (X Y : Family L) : D.pair X Y ≅ D.pair Y X where
  hom := D.cross D.R X Y
  inv := D.cross (Function.swap B) Y X
  hom_inv_id := by
    apply pair_ext
    intro a b c he x y
    rw [app_comp,app_id,h.cross_node,map_smul,h.cross_node,smul_smul,
      h.inverse]
    simp [line,he]
  inv_hom_id := by
    apply pair_ext
    intro a b c he x y
    rw [app_comp,app_id,h.cross_node,map_smul,h.cross_node,smul_smul,
      mul_comm,h.inverse]
    simp [line,h.commute b a c,he]

theorem BraidLaw.hexagon (R : Crossing L ℂ) (hR : D.Hexagon D.F R) (X Y Z : Family L) :
    D.associate X Y Z ≫ D.cross R X (D.pair Y Z) ≫ D.associate Y Z X =
      D.tensor (D.cross R X Y) (𝟙 Z) ≫ D.associate Y X Z ≫ D.tensor (𝟙 Y) (D.cross R X Z) := by
  apply pair_ext
  intro e c d hd u z
  induction u using D.induction e with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure a b he x y =>
    simp only [app_comp,tensor_node,app_id,h.cross_node,
      associate_node D _ _ _ _ _ _ _ h.toFusion,
      map_sum,map_smul,LinearMap.smul_apply,Finset.smul_sum,smul_smul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro f _
    rw [← Finset.sum_smul]
    by_cases ok : D.N c a f = true ∧ D.N b f d = true
    · simp only [← mul_assoc,hR a b c d e f he hd ok.1 ok.2]
    rcases not_and_or.mp ok with bad|bad <;>
      simp [node_false _ _ _ _ _ _ (Bool.eq_false_iff.mpr bad)]

@[instance_reducible] def BraidLaw.braided :
    letI := D.monoidal h.toFusion
    BraidedCategory (Family L) := by
  letI := D.monoidal h.toFusion
  refine ⟨h.iso,fun X _ _ f => h.naturality (𝟙 X) f, fun f Z => h.naturality f (𝟙 Z),
    h.hexagon _ h.hex,?_⟩
  intro X Y Z
  have rev : (α_ Z X Y) ≪≫ ((h.iso (X ⊗ Y) Z).symm ≪≫ (α_ X Y Z)) =
      whiskerRightIso (h.iso X Z).symm Y ≪≫
        ((α_ X Z Y) ≪≫ whiskerLeftIso X (h.iso Y Z).symm) :=
    Iso.ext (h.hexagon _ h.revHex Z X Y)
  have eq := congrArg Iso.inv rev
  simp only [Iso.trans_inv,Category.assoc] at eq
  exact eq

end
end WeylLib.Chiral.Symbols
