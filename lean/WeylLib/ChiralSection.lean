import WeylLib.ChiralMonoid

namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]
    (D : Symbols L) (B : Crossing L ℂ) (σ : L → L → L → ℂ)

def edge (a b : L) (p : L × L) :=
  (D.paired B).node (carrier L) (carrier L) (a,a) (b,b) p (basis (a,a)) (basis (b,b))

def lift (p : L × L) :=
  ∑ a, ∑ b, σ a b p.1 • edge D B a b p

def sectionMap : carrier L ⟶ (D.paired B).pair (carrier L) (carrier L) :=
  fun p => FGModuleCat.ofHom ((pick p).smulRight (lift D B σ p))

omit [Zero L] in
theorem split_basis (a : L) : app (sectionMap D B σ) (a,a) (basis (a,a)) =
    lift D B σ (a,a) := by
  change pick (a,a) (basis (a,a)) • lift D B σ (a,a) = _
  rw [pick_basis,one_smul]

variable {D B σ} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))
    (hs : D.Section σ)

include hs in
theorem section_product : sectionMap D B σ ≫ product s = 𝟙 _ := by
  apply Symbols.ext
  rintro ⟨i,j⟩ x
  by_cases hij : i = j
  · subst j
    rw [app_comp,app_id,← generate (i,i) x,map_smul,map_smul,split_basis]
    congr 1
    unfold lift
    simp only [map_sum,map_smul]
    have reduce (a b : L) :
        σ a b i • app (product s) (i,i) (edge D B a b (i,i)) =
        σ a b i • basis (i,i) := by
      cases hn : D.N a b i
      · simp [hs.support a b i hn]
      · exact congrArg (σ a b i • ·) (product_diagonal s a b i hn)
    simp_rw [reduce,← Finset.sum_smul,hs.retract,one_smul]
  · simp [absent hij x]

include q in
theorem right_collapse (z t b a i j : L) :
    app ((D.paired B).tensor (𝟙 (carrier L)) (product s)) (i,j)
      (app ((D.paired B).associate (carrier L) (carrier L) (carrier L)) (i,j)
        ((D.paired B).node ((D.paired B).pair (carrier L) (carrier L)) (carrier L)
          (a,a) (b,b) (i,j) (edge D B z t (a,a)) (basis (b,b)))) =
    ∑ w, (D.F z t b i a w * D.G z t b j a w) • edge D B z w (i,j) := by
  unfold edge
  rw [associate_node _ _ _ _ _ _ _ _ q.toFusion,Fintype.sum_prod_type,map_sum]
  apply Finset.sum_congr rfl
  intro w _
  rw [map_sum,Finset.sum_eq_single_of_mem w (Finset.mem_univ _) (by
    intro u _ huw
    rw [map_smul,tensor_node]
    have hz := absent (Ne.symm huw) (app (product s) (w,u)
      ((D.paired B).node _ _ (t,t) (b,b) (w,u) (basis (t,t)) (basis (b,b))))
    rw [hz]
    simp)]
  cases hn : D.N t b w
  · have zero : D.F z t b i a w = 0 := by
      by_contra ne
      exact Bool.false_ne_true (hn.symm.trans (s.forward _ _ _ _ _ _ ne).1)
    have hg : (D.paired B).F (z,z) (t,t) (b,b) (i,j) (a,a) (w,w) = 0 := by
      simp [paired,zero]
    rw [hg]
    simp [zero]
  · rw [map_smul,tensor_node,product_diagonal s t b w hn]
    rfl

def composite (s : D.BraidLaw B) (σ : L → L → L → ℂ) :=
  product s ≫ sectionMap D B σ

/-- On an input edge, agreement with multiplication followed by the section
is tested only on the allowed pairs of output channels. -/
theorem compare_section (a b i j : L)
    (hab : (D.paired B).N (a,a) (b,b) (i,j) = true) (f : L → L → ℂ)
    (hf : ∀ z w, D.N a b i = true → D.N a b j = true →
      D.N z w i = true → D.N z w j = true → f z w = if i = j then σ z w i else 0) :
    app (composite s σ) (i,j) (edge D B a b (i,j)) =
      ∑ z, ∑ w, f z w • edge D B z w (i,j) := by
  have h := Bool.and_eq_true_iff.mp hab
  have reduce (z w : L) : f z w • edge D B z w (i,j) =
      (if i = j then σ z w i else 0) • edge D B z w (i,j) := by
    cases hn : (D.paired B).N (z,z) (w,w) (i,j)
    · simp [edge,node_false _ _ _ _ _ _ hn]
    · have hw := Bool.and_eq_true_iff.mp hn
      rw [hf z w h.1 h.2 hw.1 hw.2]
  simp_rw [reduce]
  rw [composite,app_comp]
  by_cases hij : i = j
  · subst j
    rw [show app (product s) (i,i) (edge D B a b (i,i)) = basis (i,i)
      from product_diagonal s a b i h.1,split_basis]
    simp [lift]
  · rw [absent hij (app (product s) _ _)]
    simp [hij]

include q hs in
theorem linear_left :
    product s ≫ sectionMap D B σ =
      (D.paired B).tensor (𝟙 (carrier L)) (sectionMap D B σ) ≫
      (D.paired B).unassociate (carrier L) (carrier L) (carrier L) ≫
        (D.paired B).tensor (product s) (𝟙 (carrier L)) := by
  apply product_ext
  rintro a b ⟨i,j⟩ hab
  refine (compare_section s a b i j hab (fun z w =>
    ∑ t, σ t w b * D.G a t w i z b * D.F a t w j z b) (hs.left a b · · i j)).trans ?_
  rw [app_comp,tensor_node,split_basis,app_id]
  unfold lift
  simp only [app_comp,map_sum,map_smul]
  have eq (t w : L) := collapse s q (carrier L) a t w w b b i j (basis (w,w))
  simp only [edge,eq,coeff,Finset.smul_sum,smul_smul]
  conv_rhs => rw [Finset.sum_comm]
  conv_lhs => rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro w _
  conv_rhs => rw [Finset.sum_comm]
  simp only [Finset.sum_smul,mul_assoc]

include q hs in
theorem linear_right :
    product s ≫ sectionMap D B σ =
      (D.paired B).tensor (sectionMap D B σ) (𝟙 (carrier L)) ≫
      (D.paired B).associate (carrier L) (carrier L) (carrier L) ≫
        (D.paired B).tensor (𝟙 (carrier L)) (product s) := by
  apply product_ext
  rintro a b ⟨i,j⟩ hab
  refine (compare_section s a b i j hab (fun z w =>
    ∑ t, σ z t a * D.F z t b i a w * D.G z t b j a w) (hs.right a b · · i j)).trans ?_
  rw [app_comp,tensor_node,split_basis,app_id]
  unfold lift
  simp only [app_comp,map_sum,LinearMap.sum_apply,map_smul,LinearMap.smul_apply]
  simp only [right_collapse s q,Finset.smul_sum,smul_smul]
  apply Finset.sum_congr rfl
  intro z _
  conv_rhs => rw [Finset.sum_comm]
  simp only [Finset.sum_smul,mul_assoc]

end
end WeylLib.Chiral.Symbols.Diag
