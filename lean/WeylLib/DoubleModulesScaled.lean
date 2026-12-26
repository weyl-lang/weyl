import WeylLib.DoubleModulesRows

/-!
# Determining pointed branching with repeated summands

An isolating row may consist of several copies of one simple object.
Its squared norm alone does not force that decomposition. A lower bound on
the weight of every actual column adds the required bound on its row sum.
-/
namespace WeylLib.Topo.BranchingRows
noncomputable section
variable {I J L : Type} [Fintype I] [Fintype J] [Fintype L] [DecidableEq J]

private theorem singleEntry [DecidableEq L] (u : L → ℕ) (p : ℕ)
    (pos : 0 < p) (sq : dot u u = p*p) (total : ∑ x, u x ≤ p) :
    ∃ l, ∀ t, u t = if l = t then p else 0 := by
  have eq : ∑ t, u t * u t ≠ 0 := sq.trans_ne (Nat.mul_pos pos pos).ne'
  obtain ⟨l, _, hm⟩ := Finset.exists_ne_zero_of_sum_ne_zero eq
  have bound (x : L) : u x ≤ p :=
    (Finset.single_le_sum (f := u) (fun _ _ => Nat.zero_le _) (Finset.mem_univ x)).trans total
  have le (x : L) (_ : x ∈ Finset.univ) : u x * u x ≤ p * u x :=
    Nat.mul_le_mul_right _ (bound x)
  have sumEq : ∑ x, u x * u x = ∑ x, p * u x := by
    apply le_antisymm (Finset.sum_le_sum le)
    rw [← Finset.mul_sum]
    exact (Nat.mul_le_mul_left p total).trans_eq sq.symm
  have val : u l = p := Nat.eq_of_mul_eq_mul_right
    (Nat.pos_of_ne_zero (right_ne_zero_of_mul hm))
    ((Finset.sum_eq_sum_iff_of_le le).mp sumEq l (Finset.mem_univ _))
  refine ⟨l, fun t => ?_⟩
  split
  · next h => exact h ▸ val
  · next h =>
    have ht := Finset.single_le_sum (f := u) (fun _ _ => Nat.zero_le _)
      (Finset.mem_erase.mpr ⟨Ne.symm h, Finset.mem_univ t⟩)
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ l), val] at total
    omega

private theorem dot_single (u v : J → ℕ) (j : J) (p : ℕ)
    (h : ∀ k, v k = if j = k then p else 0) : dot u v = u j * p := by
  simp [dot, h]

private theorem weighted (a : I → J → ℕ) (b : I → L → ℕ)
    (gram : ∀ i j, dot (b i) (b j) = dot (a i) (a j))
    (u : J → J → ℕ) (v : J → L → ℕ)
    (paired : ∀ i j, dot (b i) (v j) = dot (a i) (u j))
    (pairs : ∀ i j, dot (v i) (v j) = dot (u i) (u j))
    (d : I → ℕ) (size : J → ℕ) (nz : ∀ j, 0 < size j)
    (dim : ∀ j, mix a d j = size j) (lower : ∀ j l, v j l ≠ 0 → size j ≤ mix b d l)
    (p : J → ℕ) (pos : ∀ j, 0 < p j)
    (anchor : ∀ j k, u j k = if j = k then p j else 0)
    (detected : ∀ l, ∃ i, b i l ≠ 0) :
    ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  classical
  have bound (j : J) : ∑ l, v j l ≤ p j := by
    apply Nat.le_of_mul_le_mul_left _ (nz j)
    calc
      _ = ∑ l, size j * v j l := Finset.mul_sum _ _ _
      _ ≤ dot (mix b d) (v j) :=
        Finset.sum_le_sum fun l _ => by
          by_cases e : v j l = 0
          · simp [e]
          · exact Nat.mul_le_mul_right _ (lower j l e)
      _ = dot (mix a d) (u j) := by simp only [mix_dot, paired]
      _ = size j * p j := by rw [dot_single _ _ j _ (anchor j), dim]
  have norm (j) : dot (v j) (v j) = p j * p j := by
    rw [pairs,dot_single _ _ j _ (anchor j),anchor,ite_eq_left rfl]
  choose g h using fun j => singleEntry _ _ (pos j) (norm j) (bound j)
  have same (i j) : b i (g j) = a i j := by
    have eq := paired i j
    rw [dot_single _ _ (g j) _ (h j),dot_single _ _ j _ (anchor j)] at eq
    exact Nat.eq_of_mul_eq_mul_right (pos j) eq
  have inj : Function.Injective g := by
    intro x y e
    by_contra ne
    have eq := pairs x y
    rw [dot_single _ _ (g y) _ (h y),dot_single _ _ y _ (anchor y),
      ← e,h,ite_eq_left rfl,anchor,ite_eq_right ne,zero_mul] at eq
    exact (Nat.mul_pos (pos x) (pos y)).ne' eq
  have onto : Function.Surjective g := by
    intro l
    by_contra absent
    obtain ⟨i,ne⟩ := detected l
    let w (t : L) := b i t * b i t
    have sub : Finset.univ.image g ⊆ Finset.univ.erase l := by
      intro t ht
      obtain ⟨j,_,rfl⟩ := Finset.mem_image.mp ht
      exact Finset.mem_erase.mpr ⟨fun e => absent ⟨j,e⟩, Finset.mem_univ _⟩
    have le := Finset.sum_le_sum_of_subset_of_nonneg (f := w) sub (fun _ _ _ => Nat.zero_le _)
    rw [Finset.sum_image (fun _ _ _ _ h => inj h)] at le
    have total : ∑ t, w t = ∑ j, w (g j) := by
      simp only [w,same]
      exact gram i i
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ l)] at total
    have : w l ≠ 0 := mul_ne_zero ne ne
    omega
  exact ⟨Equiv.ofBijective g ⟨inj,onto⟩,same⟩

theorem scaled (a : I → J → ℕ) (b : I → L → ℕ)
    (gram : ∀ i j, dot (b i) (b j) = dot (a i) (a j))
    (d : I → ℕ) (size : ℕ) (nz : 0 < size)
    (dim : ∀ j, mix a d j = size) (lower : ∀ l, size ≤ mix b d l)
    (f : J → I) (p : J → ℕ) (pos : ∀ j, 0 < p j)
    (anchor : ∀ j k, a (f j) k = if j = k then p j else 0)
    (detected : ∀ l, ∃ i, b i l ≠ 0) :
    ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  exact weighted a b gram (a ∘ f) (b ∘ f) (fun i j => gram i (f j))
    (fun i j => gram (f i) (f j)) d (fun _ => size) (fun _ => nz) dim
    (fun _ l _ => lower l) p pos anchor detected

private theorem remove_dot (x y z : L → ℕ) (n : ℕ) (le : ∀ t, n * z t ≤ y t) :
    dot x (fun t => y t - n * z t) + n * dot x z = dot x y := by
  rw [dot,dot,dot,Finset.mul_sum,← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun t _ => by
    rw [mul_left_comm n,← mul_add,Nat.sub_add_cancel (le t)]

/-- An anchor row may also contain a known multiple of a binary pivot row.
Its remaining terms have a local lower bound on their column weights. -/
theorem residual (a : I → J → ℕ) (b : I → L → ℕ)
    (gram : ∀ i j, dot (b i) (b j) = dot (a i) (a j))
    (d : I → ℕ) (size : J → ℕ) (nz : ∀ j, 0 < size j)
    (dim : ∀ j, mix a d j = size j)
    (f : J → I) (p q : J → ℕ) (o : I)
    (one : dot (a o) (a o) = 1)
    (lower : ∀ j l, b (f j) l ≠ 0 → size j ≤ mix b d l)
    (pos : ∀ j, 0 < p j)
    (anchor : ∀ j k, a (f j) k = (if j = k then p j else 0) + q j * a o k)
    (detected : ∀ l, ∃ i, b i l ≠ 0) :
    ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  classical
  let u (j k : J) := a (f j) k - q j * a o k
  let v (j : J) (l : L) := b (f j) l - q j * b o l
  have al (j k) : q j * a o k ≤ a (f j) k := by rw [anchor]; exact Nat.le_add_left _ _
  have bl (j l) : q j * b o l ≤ b (f j) l := by
    by_cases h : b o l = 0
    · simp [h]
    have norm := (gram o o).trans one
    have bd : b o l * b o l ≤ dot (b o) (b o) :=
      Finset.single_le_sum (f := fun t => b o t * b o t) (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
    have val : b o l = 1 := by nlinarith [Nat.pos_of_ne_zero h]
    have piv (t) : b o t = if l = t then 1 else 0 := by
      by_cases e : l = t
      · subst t; simp [val]
      rw [ite_eq_right e]
      have ht := Finset.single_le_sum (f := fun t => b o t * b o t) (fun _ _ => Nat.zero_le _)
        (Finset.mem_erase.mpr ⟨Ne.symm e,Finset.mem_univ t⟩)
      rw [dot,← Finset.sum_erase_add _ _ (Finset.mem_univ l),val] at norm
      nlinarith
    have e := gram (f j) o
    rw [dot_single _ _ l 1 piv,mul_one] at e
    have r := remove_dot (a o) _ _ _ (al j)
    rw [symmetric (a o) (a (f j)),one,mul_one,← e] at r
    rw [val,mul_one]
    omega
  have pair (i j) : dot (b i) (v j) = dot (a i) (u j) := by
    apply Nat.add_right_cancel (m := q j * dot (a i) (a o))
    unfold u v
    rw [remove_dot _ _ _ _ (al j),← gram,← gram,remove_dot _ _ _ _ (bl j)]
  have both (i j) : dot (v i) (v j) = dot (u i) (u j) := by
    rw [symmetric,symmetric (u i)]
    apply Nat.add_right_cancel (m := q i * dot (u j) (a o))
    rw [symmetric (u j) (a o),← pair,symmetric (b o)]
    change dot (v j) (fun t => b (f i) t - q i * b o t) + _ = _
    rw [remove_dot _ _ _ _ (bl i),symmetric,pair,symmetric (a (f i)),symmetric (v j) (b o),pair,
      symmetric (a o)]
    exact (remove_dot (u j) _ _ _ (al i)).symm
  apply weighted a b gram u v pair both d size nz dim _ p pos _ detected
  · exact fun j l h => lower j l (fun e => h (by simp [v,e]))
  · intro j k
    simp [u,anchor]

end
end WeylLib.Topo.BranchingRows
