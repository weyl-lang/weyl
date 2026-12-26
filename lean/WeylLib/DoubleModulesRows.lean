import WeylLib.ModuleStructure

/-! Recovering a nonnegative integral matrix from its row Gram matrix.

Columns with identical profiles may be permuted. The finite certificate
exhibits one row per class which is the class indicator. When its squared
norm is below four, every nonnegative integral realization is also binary.
All other rows then follow from linear relations among the rows. -/
namespace WeylLib.Topo.BranchingRows
noncomputable section

variable {I J K L : Type} [Fintype J] [Fintype K] [Fintype L] [DecidableEq K]

def dot (u v : J → ℕ) := ∑ j, u j * v j

theorem symmetric (u v : J → ℕ) : dot u v = dot v u := by
  simp only [dot,mul_comm]

theorem equal_of_dot (u v : J → ℕ) (h : dot u u = dot u v) (t : dot v u = dot v v) : u = v := by
  have e : ∑ j, 2 * (u j * v j) = ∑ j, (u j * u j + v j * v j) := by
    rw [Finset.sum_add_distrib,← Finset.mul_sum]
    change 2 * dot u v = dot u u + dot v v
    rw [h,← t,symmetric v u,two_mul]
  have le (j : J) : 2 * (u j * v j) ≤ u j * u j + v j * v j := by
    rcases le_total (u j) (v j) with h|h <;> nlinarith [Nat.mul_le_mul h h]
  funext j
  have eq := (Finset.sum_eq_sum_iff_of_le (fun j _ => le j)).mp e j (Finset.mem_univ j)
  nlinarith

def mix (u : K → J → ℕ) (d : K → ℕ) (j : J) := ∑ k, d k * u k j

omit [DecidableEq K] in
theorem mix_dot (u : K → J → ℕ) (d : K → ℕ) (v : J → ℕ) :
    dot (mix u d) v = ∑ k, d k * dot (u k) v := by
  simp only [mix,dot,Finset.sum_mul,Finset.mul_sum,mul_assoc]
  rw [Finset.sum_comm]

variable (a : I → J → ℕ) (b : I → L → ℕ)
  (gram : ∀ i j, dot (b i) (b j) = dot (a i) (a j))
  (f : K → I) (c : J → K) (d : I → K → ℕ)
  (unit : ∀ k j, a (f k) j = if k = c j then 1 else 0)
  (profile : ∀ i j, a i j = d i (c j))
  (small : ∀ k, dot (a (f k)) (a (f k)) < 4)
  (binary : ∀ k l, b (f k) l ≤ 1)
  (detected : ∀ l, ∃ i, b i l ≠ 0)

include gram unit profile in
theorem relations (i : I) : b i = mix (b ∘ f) (d i) := by
  have expand : mix (a ∘ f) (d i) = a i := by
    funext j
    simp [mix,unit,profile i j]
  have r (j) : dot (b i) (b j) = dot (mix (b ∘ f) (d i)) (b j) := by
    simp only [mix_dot,Function.comp_apply,gram]
    exact (congrArg (fun u => dot u (a j)) expand.symm).trans (mix_dot _ _ _)
  apply equal_of_dot
  · rw [symmetric (b i) (mix _ _),← r]
  · rw [mix_dot,mix_dot (b ∘ f) (d i) (mix _ _)]
    apply Finset.sum_congr rfl
    intro k _
    rw [symmetric,symmetric _ (mix _ _)]
    exact congrArg (d i k * ·) (r (f k))

include gram unit profile binary detected in
theorem codes : ∃ q : L → K, ∀ k l, b (f k) l = if k = q l then 1 else 0 := by
  classical
  have pos (l) : ∃ k, b (f k) l ≠ 0 := by
    by_contra! h
    obtain ⟨i,hi⟩ := detected l
    rw [relations a b gram f c d unit profile i] at hi
    simp [mix,h] at hi
  choose q hq using pos
  refine ⟨q,?_⟩
  intro k l
  have bound (t) : b (f k) l * b (f t) l ≤ dot (b (f k)) (b (f t)) :=
    Finset.single_le_sum (f := fun x => b (f k) x * b (f t) x)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  split
  · next e =>
    subst k
    exact le_antisymm (binary _ _) (Nat.one_le_iff_ne_zero.mpr (hq l))
  · next ne =>
    have z : dot (a (f k)) (a (f (q l))) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      rw [unit,unit]
      split_ifs <;> first | simp | grind
    have h := bound (q l)
    rw [gram,z] at h
    exact (Nat.mul_eq_zero.mp (Nat.eq_zero_of_le_zero h)).resolve_right (hq l)

omit [Fintype K] in
theorem fiber_count {k : K} (f : J → K) (u : J → ℕ)
    (eq : ∀ j, u j = if k = f j then 1 else 0) :
    dot u u = Fintype.card {j // f j = k} := by
  classical
  rw [Fintype.card_subtype]
  have e (j) : u j * u j = if f j = k then 1 else 0 := by
    rw [eq]
    split_ifs <;> first | rfl | simp_all
  simp only [dot,e,Finset.sum_boole,Nat.cast_id]

include gram unit profile binary detected in
theorem uniqueBinary : ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  classical
  obtain ⟨q,hq⟩ := codes a b gram f c d unit profile binary detected
  have counts (k) : Fintype.card {j // c j = k} = Fintype.card {l // q l = k} :=
    (fiber_count c _ (unit k)).symm.trans ((gram (f k) (f k)).symm.trans (fiber_count q _ (hq k)))
  let p k := Fintype.equivOfCardEq (counts k)
  let e := (Equiv.sigmaFiberEquiv c).symm.trans
    ((Equiv.sigmaCongrRight p).trans (Equiv.sigmaFiberEquiv q))
  have label (j) : q (e j) = c j := (p (c j) ⟨j,rfl⟩).property
  refine ⟨e,?_⟩
  intro i j
  rw [relations a b gram f c d unit profile i,profile]
  simp [mix,hq,label]

include gram unit profile small detected in
theorem unique : ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  apply uniqueBinary a b gram f c d unit profile _ detected
  intro k l
  have bd : b (f k) l * b (f k) l ≤ dot (b (f k)) (b (f k)) :=
    Finset.single_le_sum (f := fun x => b (f k) x * b (f k) x)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  have lt := lt_of_le_of_lt bd ((gram _ _).trans_lt (small _))
  nlinarith

include gram unit profile detected in
theorem uniqueWeighted [Fintype I] (w : I → ℕ) (size : ℕ)
    (nz : 0 < size) (dims : ∀ k, mix d w k = size)
    (upper : ∀ l, mix b w l ≤ size) :
    ∃ e : J ≃ L, ∀ i j, b i (e j) = a i j := by
  apply uniqueBinary a b gram f c d unit profile _ detected
  intro k l
  apply Nat.le_of_mul_le_mul_left _ nz
  rw [mul_one]
  apply le_trans _ (upper l)
  rw [← dims k,mix,Finset.sum_mul]
  apply Finset.sum_le_sum
  intro i _
  rw [mul_assoc,relations a b gram f c d unit profile i]
  apply Nat.mul_le_mul_left
  exact Finset.single_le_sum (f := fun t => d i t * b (f t) l)
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)

end
end WeylLib.Topo.BranchingRows
