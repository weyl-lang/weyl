import WeylLib.ChiralUnit

namespace WeylLib.Chiral.Symbols
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] (D : Symbols L)

theorem tensor_id (X Y : Family L) :
    D.tensor (𝟙 X) (𝟙 Y) = 𝟙 (D.pair X Y) := by
  apply pair_ext
  intros
  rw [tensor_node]
  rfl

theorem tensor_comp {X Y Z X' Y' Z' : Family L}
    (f : X ⟶ Y) (g : X' ⟶ Y') (f' : Y ⟶ Z) (g' : Y' ⟶ Z') :
    D.tensor f g ≫ D.tensor f' g' = D.tensor (f ≫ f') (g ≫ g') := by
  apply pair_ext
  intros
  simp only [app_comp,tensor_node]

variable [Zero L] (h : D.Fusion)
include h

theorem associate_nat {X Y Z X' Y' Z' : Family L}
    (f : X ⟶ X') (g : Y ⟶ Y') (k : Z ⟶ Z') :
    D.tensor (D.tensor f g) k ≫ D.associate X' Y' Z' =
      D.associate X Y Z ≫ D.tensor f (D.tensor g k) := by
  apply pair_ext
  intro e c d he u z
  induction u using D.induction e with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure a b _ x y =>
    simp only [app_comp,tensor_node,associate_node D _ _ _ _ _ _ _ h,map_sum,map_smul]

set_option maxHeartbeats 1000000 in
theorem pentagon (X Y Z W : Family L) :
    D.tensor (D.associate X Y Z) (𝟙 W) ≫ D.associate X (D.pair Y Z) W ≫
        D.tensor (𝟙 X) (D.associate Y Z W) =
      D.associate (D.pair X Y) Z W ≫ D.associate X Y (D.pair Z W) := by
  apply pair_ext
  intro k d m hm u w
  induction u using D.induction k with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure e c hk v z =>
    induction v using D.induction e with
    | zero => simp
    | add u v hu hv => simp [hu,hv]
    | pure a b he x y =>
      simp only [app_comp,tensor_node,app_id,associate_node D _ _ _ _ _ _ _ h,
        map_sum,map_smul,LinearMap.sum_apply,LinearMap.smul_apply,
        Finset.smul_sum,smul_smul]
      conv_lhs => rw [Finset.sum_comm]
      conv_rhs => rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro n _
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro l _
      simp_rw [← Finset.sum_smul]
      by_cases all : D.N c d l = true ∧ D.N b l n = true ∧ D.N a n m = true
      · rw [h.pentagon a b c d m e k l n he hk hm all.1 all.2.1 all.2.2]
        simp only [mul_assoc]
      rcases not_and_or.mp all with bad|bad
      · simp [node_false _ _ _ _ _ _ (Bool.eq_false_iff.mpr bad)]
      rcases not_and_or.mp bad with bad|bad <;>
        simp [node_false _ _ _ _ _ _ (Bool.eq_false_iff.mpr bad)]

@[instance_reducible] def monoidalStruct : MonoidalCategoryStruct (Family L) where
  tensorObj := D.pair
  tensorHom := D.tensor
  whiskerLeft X _ _ f := D.tensor (𝟙 X) f
  whiskerRight f Y := D.tensor f (𝟙 Y)
  tensorUnit := one L
  associator X Y Z := D.associator X Y Z h
  leftUnitor X := D.leftIso X h
  rightUnitor X := D.rightIso X h

@[instance_reducible] def monoidal : MonoidalCategory (Family L) :=
  letI := D.monoidalStruct h
  MonoidalCategory.ofTensorHom D.tensor_id (by intros; rfl) (by intros; rfl)
    D.tensor_comp (D.associate_nat h) (D.left_nat h) (D.right_nat h)
    (D.pentagon h) (D.triangle h)

end
end WeylLib.Chiral.Symbols
