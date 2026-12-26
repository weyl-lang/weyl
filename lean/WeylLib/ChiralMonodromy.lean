import WeylLib.ChiralFusion

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] {D : Symbols L}

theorem simple_label (X : Family L) [Simple X] : ∃ i, Nonempty (X ≅ point i) := by
  have some : ∃ i, Nontrivial (X i) := by
    by_contra! hall
    apply id_ne_zero X
    apply Symbols.ext
    intro i x
    exact (hall i).elim _ _
  obtain ⟨i,hi⟩ := some
  have hs : Simple (point i) := (point_simple i).simple
  have : FiniteDimensional ℂ (point i ⟶ X) := homFinite _ _
  have h : Nontrivial (point i ⟶ X) :=
    (finrank_pos_iff (R := ℂ)).mp (by rw [from_point_rank]; exact finrank_pos_iff.mpr hi)
  obtain ⟨f,hf⟩ := exists_ne (0 : point i ⟶ X)
  have : IsIso f := isIso_of_hom_simple hf
  exact ⟨i,⟨(asIso f).symm⟩⟩

omit [Fintype L] in
theorem point_zero (i a : L) (h : a ≠ i) (x : point i a) : x = 0 := by
  have sub : Subsingleton (point i a) := by
    by_contra! hnt
    have hp := (finrank_pos_iff (R := ℂ)).mpr hnt
    simp [point,h] at hp
  exact sub.elim _ _

theorem rank_path (D : Symbols L) (i j k : L) :
    finrank ℂ (D.pair (point i) (point j) k) = if D.N i j k then 1 else 0 := by
  rw [pair_rank]
  simp only [point,rank_ofRanks]
  rw [Finset.sum_eq_single i]
  · rw [Finset.sum_eq_single j]
    · simp
    · intro b _ hb; simp [hb]
    · simp
  · intro a _ ha; simp [ha]
  · simp

variable [Zero L] {B : Crossing L ℂ} (s : D.BraidLaw B)
include s in
theorem monodromy (i j k : L) :
    app (D.cross D.R (point i) (point j) ≫ D.cross D.R (point j) (point i)) k =
    (D.R i j k * D.R j i k) • LinearMap.id := by
  apply LinearMap.ext
  intro u
  induction u using D.induction k with
  | zero => simp
  | add u v hu hv => rw [map_add,map_add,hu,hv]
  | pure a b hn x y =>
    by_cases ha : a = i
    · subst a
      by_cases hb : b = j
      · subst b
        rw [app_comp,s.cross_node,map_smul,s.cross_node,smul_smul]
        rfl
      · simp [point_zero j b hb y]
    · simp [point_zero i a ha x]

end
end WeylLib.Chiral.Symbols
