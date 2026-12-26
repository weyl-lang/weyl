import WeylLib.ChiralAxis

namespace WeylLib.Chiral.Symbols.Vacuum
open CategoryTheory MonoidalCategory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    {B : Crossing L ℂ} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))

theorem separate_natural {X Y Z W : Family L} (f : X ⟶ Y) (g : Z ⟶ W) :
    separate D B X Z ≫ (D.paired B).tensor (map f) (map g) =
      map (D.tensor f g) ≫ separate D B Y W := by
  apply ext
  intro c u
  induction u using D.induction c with
  | zero => simp
  | add u v hu hv => simp only [map_add,hu,hv]
  | pure a b hn x y =>
    rw [app_comp,app_comp,separate_node,tensor_node,map_put,map_put,map_put,
      tensor_node,separate_node]

omit [Fintype L] in
theorem map_id (X : Family L) : map (𝟙 X) = 𝟙 (obj X) := (embed L).map_id X

include s q in
theorem separate_assoc (X Y Z : Family L)
    (u : D.G 0 0 0 0 0 0 = 1) :
    separate D B (D.pair X Y) Z ≫ (D.paired B).tensor (separate D B X Y) (𝟙 (obj Z)) ≫
        (D.paired B).associate (obj X) (obj Y) (obj Z) =
      map (D.associate X Y Z) ≫ separate D B X (D.pair Y Z) ≫
        (D.paired B).tensor (𝟙 (obj X)) (separate D B Y Z) := by
  apply ext
  intro d t
  induction t using D.induction d with
  | zero => simp
  | add t v ht hv => simp only [map_add,ht,hv]
  | pure e c he w z =>
    induction w using D.induction e with
    | zero => simp
    | add w v hw hv => simp only [map_add,LinearMap.add_apply,hw,hv]
    | pure a b ha x y =>
      rw [app_comp,app_comp,app_comp,app_comp,separate_node,tensor_node,separate_node,app_id,
        map_put,associate_node D _ _ _ _ _ _ _ s.toFusion,
        associate_node _ _ _ _ _ _ _ _ q.toFusion,Fintype.sum_prod_type]
      simp only [map_sum,map_smul]
      apply Finset.sum_congr rfl
      intro f _
      rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_univ _)]
      · rw [separate_node,tensor_node,app_id,separate_node]
        simp [paired,u]
      · intro i _ hi
        have hn : (D.paired B).N (b,0) (c,0) (f,i) = false := by
          simp [paired,Bool.eq_false_iff.mpr (mt (s.vacuum 0 i).mp (Ne.symm hi))]
        simp [node_false _ _ _ _ _ _ hn]

theorem separate_left (X : Family L) :
    (D.paired B).leftInv (obj X) =
      map (D.leftInv X) ≫ separate D B (one L) X ≫
        (D.paired B).tensor unitInv (𝟙 (obj X)) := by
  apply ext
  intro i x
  rw [app_comp,app_comp,map_put]
  change _ = app _ (i,0) (app _ (i,0) (put _ (i,0)
    (D.node (one L) X 0 i i (scalar L) x)))
  rw [separate_node,tensor_node,unitInv_scalar,app_id]
  rfl

theorem separate_right (X : Family L) :
    (D.paired B).rightInv (obj X) =
      map (D.rightInv X) ≫ separate D B X (one L) ≫
        (D.paired B).tensor (𝟙 (obj X)) unitInv := by
  apply ext
  intro i x
  rw [app_comp,app_comp,map_put]
  change _ = app _ (i,0) (app _ (i,0) (put _ (i,0)
    (D.node X (one L) i 0 i x (scalar L))))
  rw [separate_node,tensor_node,unitInv_scalar,app_id]
  rfl

/-- The inclusion of the first tensor factor preserves its associator,
because the associator on the three vacuum lines is the identity. -/
@[instance_reducible] def monoidal (u : D.G 0 0 0 0 0 0 = 1) :
    letI := D.monoidal s.toFusion
    letI := (D.paired B).monoidal q.toFusion
    (embed L).Monoidal := by
  letI := D.monoidal s.toFusion
  letI := (D.paired B).monoidal q.toFusion
  apply Functor.CoreMonoidal.toMonoidal
  refine Functor.CoreMonoidal.mk' unit (fun X Y => comparison X Y s)
    ?_ ?_ (fun X Y Z => separate_assoc s q X Y Z u) separate_left separate_right
  · intro X Y f Z
    have t := separate_natural (D := D) (B := B) f (𝟙 Z)
    rw [map_id] at t
    exact t
  · intro Y Z X f
    have t := separate_natural (D := D) (B := B) (𝟙 X) f
    rw [map_id] at t
    exact t

end
end WeylLib.Chiral.Symbols.Vacuum
