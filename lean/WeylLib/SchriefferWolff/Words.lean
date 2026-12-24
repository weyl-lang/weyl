import WeylLib.LinkedCluster.Weight
import WeylLib.SchriefferWolff.Unitary
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import WeylLib.SchriefferWolff.EffectiveHamiltonian
import Mathlib.LinearAlgebra.Pi
/-!

# The effective Hamiltonian as a sum over words

## i. Overview

Let `Q` be an unperturbed Hamiltonian and `T i` finitely many operators, each of which
changes `Q` by a definite amount `μ i`. A word is a product `T i₁ * ⋯ * T iₙ`; it changes
`Q` by `μ i₁ + ⋯ + μ iₙ`.

This file shows that the block diagonalization of `Q + x ∑ i, T i` is given, at order `n`,
by linear combinations of the words of length `n`,

`Uₙ = ∑ c (i₁, …, iₙ) T i₁ * ⋯ * T iₙ`, `Eₙ = ∑ d (i₁, …, iₙ) T i₁ * ⋯ * T iₙ`,

whose coefficients `c` and `d` are scalars that depend on the transfers `μ` alone, and
not on the operators or on the algebra they live in. The coefficients are determined by a
recursion on the length of the word: with `M l` the transfer of the word `l`,

`M l * c l + d l = c (l without its last letter) - ∑ d l₁ * c l₂`,

the sum running over the splittings `l = l₁ ++ l₂` into two non-empty words, together
with `d l = 0` when `M l ≠ 0` and `c l = 0` when `M l = 0`. In particular the effective
Hamiltonian at order `n` only contains words of length `n` that conserve `Q`.

The gauge is that of `WeylLib.SchriefferWolff.exists_blockDiagonalization`: the
similarity has off-diagonal higher coefficients. The coefficients of the flow equation
method of Knetter and Uhrig belong to a unitary similarity; the two effective
Hamiltonians differ by a block-diagonal similarity
(`WeylLib.SchriefferWolff.exists_blockDiagonal_intertwiner`).

## ii. Key results

- `wordSum` : the sum over the words of a given length with given coefficients.
- `IsWordCoeff` : the recursion for the coefficients.
- `exists_isWordCoeff`, `IsWordCoeff.unique` : the recursion has a solution, and two
  solutions agree in `c` and, on non-empty words, in `d`.
- `IsWordCoeff.intertwines` : the series built from a solution block-diagonalize
  `Q + x ∑ i, T i`.
- `IsWordCoeff.eq_of_intertwines` : every block diagonalization in the same gauge is the
  one built from the solution.

## iii. Table of contents

- A. Sums over words
- B. The recursion for the coefficients
- C. The block diagonalization
- D. Existence and uniqueness of the coefficients

## iv. References

- C. Knetter and G. S. Uhrig, Eur. Phys. J. B 13, 209 (2000).
- C. Knetter, K. P. Schmidt and G. S. Uhrig, J. Phys. A 36, 7889 (2003).

-/

namespace WeylLib.SchriefferWolff

open PowerSeries Finset

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] {ι : Type*}

/-!

## A. Sums over words

-/

section wordSum

variable [Fintype ι]

/-- The sum of the words `T i₁ * ⋯ * T iₙ` of length `n`, the word of the letters `l`
weighted by `c l`, as a linear map in the coefficients `c`. -/
def wordSum (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (T : ι → A) :
    ℕ → (List ι → 𝕜) →ₗ[𝕜] A
  | 0 => (LinearMap.proj ([] : List ι) : (List ι → 𝕜) →ₗ[𝕜] 𝕜).smulRight (1 : A)
  | n + 1 => ∑ i, LinearMap.mulLeft 𝕜 (T i) ∘ₗ wordSum 𝕜 T n ∘ₗ
      LinearMap.funLeft 𝕜 𝕜 (List.cons i)

lemma wordSum_zero (T : ι → A) (c : List ι → 𝕜) : wordSum 𝕜 T 0 c = c [] • (1 : A) := rfl

lemma wordSum_succ (T : ι → A) (n : ℕ) (c : List ι → 𝕜) :
    wordSum 𝕜 T (n + 1) c = ∑ i, T i * wordSum 𝕜 T n (fun l => c (i :: l)) := by
  rw [wordSum, LinearMap.sum_apply]
  rfl

/-- The sum over the words of length `n` only depends on the coefficients of the words of
length `n`. -/
lemma wordSum_congr (T : ι → A) {n : ℕ} {c c' : List ι → 𝕜}
    (h : ∀ l, l.length = n → c l = c' l) : wordSum 𝕜 T n c = wordSum 𝕜 T n c' := by
  induction n generalizing c c' with
  | zero => rw [wordSum_zero, wordSum_zero, h [] rfl]
  | succ n ih =>
    rw [wordSum_succ, wordSum_succ]
    exact sum_congr rfl fun i _ => by rw [ih fun l hl => h (i :: l) (by simp [hl])]

/-- The product of two sums over words is the sum over the concatenated words. -/
lemma wordSum_mul (T : ι → A) (c c' : List ι → 𝕜) {n m N : ℕ} (h : n + m = N) :
    wordSum 𝕜 T n c * wordSum 𝕜 T m c'
      = wordSum 𝕜 T N (fun l => c (l.take n) * c' (l.drop n)) := by
  subst h
  induction n generalizing c with
  | zero =>
    rw [wordSum_zero, smul_mul_assoc, one_mul]
    simp only [Nat.zero_add, List.take_zero, List.drop_zero]
    exact (map_smul (wordSum 𝕜 T m) (c []) c').symm
  | succ n ih =>
    have e : n + 1 + m = n + m + 1 := by omega
    rw [wordSum_succ, sum_mul, e, wordSum_succ]
    refine sum_congr rfl fun i _ => ?_
    rw [mul_assoc, ih]
    simp only [List.take_succ_cons, List.drop_succ_cons]

lemma wordSum_one_const (T : ι → A) : wordSum 𝕜 T 1 (fun _ => 1) = ∑ i, T i := by
  rw [wordSum_succ]
  simp [wordSum_zero]

/-- The commutator with `Q` multiplies the coefficient of each word by its transfer. -/
lemma comm_wordSum {Q : A} {T : ι → A} {μ : ι → 𝕜}
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) (n : ℕ) (c : List ι → 𝕜) :
    comm 𝕜 Q (wordSum 𝕜 T n c) = wordSum 𝕜 T n (fun l => (l.map μ).sum * c l) := by
  induction n generalizing c with
  | zero => simp [wordSum_zero]
  | succ n ih =>
    rw [wordSum_succ, wordSum_succ, map_sum]
    refine sum_congr rfl fun i _ => ?_
    have h1 : μ i • wordSum 𝕜 T n (fun l => c (i :: l))
        = wordSum 𝕜 T n (fun l => μ i * c (i :: l)) :=
      (map_smul (wordSum 𝕜 T n) (μ i) _).symm
    rw [comm_mul, show comm 𝕜 Q (T i) = μ i • T i from hT i, ih, smul_mul_assoc,
      ← mul_smul_comm, h1, ← mul_add, ← map_add]
    congr 2
    funext l
    simp [add_mul]

/-- A sum over words none of which conserves `Q` is off-diagonal, also after
multiplication by an element `Y` of definite transfer. -/
lemma mul_wordSum_mem_offDiagonal {Q : A} {T : ι → A} {μ : ι → 𝕜}
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) {Y : A} {m₀ : 𝕜}
    (hY : HasEnergyTransfer Q m₀ Y) (n : ℕ) (c : List ι → 𝕜)
    (hc : ∀ l, l.length = n → m₀ + (l.map μ).sum = 0 → c l = 0) :
    Y * wordSum 𝕜 T n c ∈ offDiagonal 𝕜 Q := by
  induction n generalizing Y m₀ c with
  | zero =>
    rw [wordSum_zero, mul_smul_comm, mul_one]
    by_cases h : m₀ = 0
    · rw [hc [] rfl (by simp [h]), zero_smul]
      exact zero_mem _
    · exact Submodule.smul_mem _ _ (hY.mem_offDiagonal h)
  | succ n ih =>
    rw [wordSum_succ, mul_sum]
    refine Submodule.sum_mem _ fun i _ => ?_
    rw [← mul_assoc]
    exact ih (hY.mul (hT i)) _ fun l hl h =>
      hc (i :: l) (by simp [hl]) (by simpa [add_assoc] using h)

/-- A sum over words all of which conserve `Q` is block-diagonal. -/
lemma wordSum_mem_blockDiagonal {Q : A} {T : ι → A} {μ : ι → 𝕜}
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) (n : ℕ) {d : List ι → 𝕜}
    (hd : ∀ l, (l.map μ).sum ≠ 0 → d l = 0) : wordSum 𝕜 T n d ∈ blockDiagonal 𝕜 Q := by
  have h : (fun l : List ι => (l.map μ).sum * d l) = 0 := by
    funext l
    by_cases hl : (l.map μ).sum = 0
    · simp [hl]
    · simp [hd l hl]
  rw [mem_blockDiagonal_iff_comm_eq_zero, comm_wordSum hT, h, map_zero]

end wordSum

/-!

## B. The recursion for the coefficients

-/

/-- The right-hand side of the recursion at the word `l`: the coefficient `c` of `l`
without its last letter, minus the products `d l₁ * c l₂` over the splittings
`l = l₁ ++ l₂` into two non-empty words. -/
def wordRemainder (c d : List ι → 𝕜) (l : List ι) : 𝕜 :=
  c l.dropLast - ∑ k ∈ range (l.length - 1), d (l.take (k + 1)) * c (l.drop (k + 1))

/-- The coefficients `c` of the similarity and `d` of the effective Hamiltonian solve the
recursion for the transfers `μ`. -/
structure IsWordCoeff (μ : ι → 𝕜) (c d : List ι → 𝕜) : Prop where
  /-- The similarity starts with the identity. -/
  nil : c [] = 1
  /-- The equation solved at each word. -/
  step : ∀ l, l ≠ [] → (l.map μ).sum * c l + d l = wordRemainder c d l
  /-- The effective Hamiltonian only contains words that conserve `Q`. -/
  conserving : ∀ l, (l.map μ).sum ≠ 0 → d l = 0
  /-- The similarity only contains words that do not conserve `Q`. -/
  nonconserving : ∀ l, l ≠ [] → (l.map μ).sum = 0 → c l = 0

/-!

## C. The block diagonalization

-/

section series

variable [Fintype ι]

/-- The similarity with coefficients `c`: its coefficient at order `n` is the sum over the
words of length `n`. -/
def wordSeries (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (T : ι → A)
    (c : List ι → 𝕜) : A⟦X⟧ :=
  mk fun n => wordSum 𝕜 T n c

/-- The effective Hamiltonian with coefficients `d`: the unperturbed Hamiltonian `Q` at
order zero and the sum over the words of length `n` at order `n`. -/
def effectiveSeries (Q : A) (T : ι → A) (d : List ι → 𝕜) : A⟦X⟧ :=
  mk fun n => if n = 0 then Q else wordSum 𝕜 T n d

variable {Q : A} {T : ι → A} {μ : ι → 𝕜} {c d : List ι → 𝕜}

lemma IsWordCoeff.constantCoeff_wordSeries (h : IsWordCoeff μ c d) :
    constantCoeff (wordSeries 𝕜 T c) = 1 := by
  rw [← coeff_zero_eq_constantCoeff_apply, wordSeries, coeff_mk, wordSum_zero, h.nil, one_smul]

lemma constantCoeff_effectiveSeries : constantCoeff (effectiveSeries Q T d) = Q := by
  rw [← coeff_zero_eq_constantCoeff_apply, effectiveSeries, coeff_mk]
  simp

lemma IsWordCoeff.coeff_wordSeries_mem_offDiagonal (h : IsWordCoeff μ c d)
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) (n : ℕ) :
    coeff (n + 1) (wordSeries 𝕜 T c) ∈ offDiagonal 𝕜 Q := by
  have h1 : HasEnergyTransfer Q (0 : 𝕜) (1 : A) :=
    (hasEnergyTransfer_zero_iff Q 1).mpr (Commute.one_right Q)
  have h2 := mul_wordSum_mem_offDiagonal hT h1 (n + 1) c fun l hl hM =>
    h.nonconserving l (by rintro rfl; simp at hl) (by simpa using hM)
  rw [one_mul] at h2
  rw [wordSeries, coeff_mk]
  exact h2

lemma IsWordCoeff.coeff_effectiveSeries_mem_blockDiagonal (h : IsWordCoeff μ c d)
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) (n : ℕ) :
    coeff n (effectiveSeries Q T d) ∈ blockDiagonal 𝕜 Q := by
  rw [effectiveSeries, coeff_mk]
  split_ifs
  · exact self_mem_blockDiagonal Q
  · exact wordSum_mem_blockDiagonal hT n h.conserving

/-- The recursion at the words of length `n + 1`, summed over the words. -/
lemma IsWordCoeff.wordSum_take (h : IsWordCoeff μ c d) (T : ι → A) (n : ℕ) :
    wordSum 𝕜 T (n + 1) (fun l => c (l.take n))
      = wordSum 𝕜 T (n + 1)
          (fun l => ∑ k ∈ range (n + 1), d (l.take (k + 1)) * c (l.drop (k + 1)))
        + wordSum 𝕜 T (n + 1) (fun l => (l.map μ).sum * c l) := by
  refine (wordSum_congr T (c' := fun l =>
    (∑ k ∈ range (n + 1), d (l.take (k + 1)) * c (l.drop (k + 1)))
      + (l.map μ).sum * c l) fun l hl => ?_).trans (map_add _ _ _)
  have hne : l ≠ [] := by
    rintro rfl
    simp at hl
  have ht : l.take (n + 1) = l := List.take_of_length_le (by omega)
  have hd : l.drop (n + 1) = [] := List.drop_of_length_le (by omega)
  have hr := h.step l hne
  rw [wordRemainder, List.dropLast_eq_take, hl, Nat.add_sub_cancel] at hr
  rw [sum_range_succ, ht, hd, h.nil, mul_one]
  linear_combination -hr

/-- **The block diagonalization by sums over words**: the series built from a solution of
the recursion satisfy `U * (Q + x ∑ i, T i) = E * U`. -/
theorem IsWordCoeff.intertwines (h : IsWordCoeff μ c d)
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) :
    wordSeries 𝕜 T c * (C Q + C (∑ i, T i) * X)
      = effectiveSeries Q T d * wordSeries 𝕜 T c := by
  ext n
  rcases n with _ | n
  · have hU := h.constantCoeff_wordSeries (T := T)
    have hE := constantCoeff_effectiveSeries (Q := Q) (T := T) (d := d)
    rw [← coeff_zero_eq_constantCoeff_apply] at hU hE
    simp [coeff_mul, hU, hE]
  · have hV : wordSum 𝕜 T n c * ∑ i, T i = wordSum 𝕜 T (n + 1) (fun l => c (l.take n)) := by
      rw [← wordSum_one_const (𝕜 := 𝕜) T, wordSum_mul T c _ rfl]
      simp
    have hS : ∑ k ∈ range (n + 1), wordSum 𝕜 T (k + 1) d * wordSum 𝕜 T (n - k) c
        = wordSum 𝕜 T (n + 1)
          (fun l => ∑ k ∈ range (n + 1), d (l.take (k + 1)) * c (l.drop (k + 1))) := by
      have e : (fun l : List ι => ∑ k ∈ range (n + 1), d (l.take (k + 1)) * c (l.drop (k + 1)))
          = ∑ k ∈ range (n + 1), fun l : List ι => d (l.take (k + 1)) * c (l.drop (k + 1)) := by
        funext l
        rw [Finset.sum_apply]
      rw [e, map_sum]
      exact sum_congr rfl fun k hk =>
        wordSum_mul T d c (by have := mem_range.mp hk; omega)
    have hk := comm_wordSum hT (n + 1) c
    rw [comm_apply] at hk
    rw [mul_add, map_add, ← mul_assoc, coeff_succ_mul_X, coeff_mul_C, coeff_mul_C, coeff_mul,
      Nat.sum_antidiagonal_eq_sum_range_succ
        (fun i j => coeff i (effectiveSeries Q T d) * coeff j (wordSeries 𝕜 T c)),
      sum_range_succ']
    simp only [wordSeries, effectiveSeries, coeff_mk, Nat.add_one_ne_zero, ↓reduceIte,
      Nat.sub_zero, Nat.add_sub_add_right]
    rw [hV, hS, h.wordSum_take T n, ← hk]
    abel

/-- Every block diagonalization of `Q + x ∑ i, T i` whose similarity has off-diagonal
higher coefficients is the one built from the solution of the recursion. -/
theorem IsWordCoeff.eq_of_intertwines (h : IsWordCoeff μ c d)
    (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i)) (hQ : IsSplit 𝕜 Q) {U E : A⟦X⟧}
    (hU : constantCoeff U = 1) (hE : constantCoeff E = Q)
    (hUo : ∀ n, coeff (n + 1) U ∈ offDiagonal 𝕜 Q) (hEb : ∀ n, coeff n E ∈ blockDiagonal 𝕜 Q)
    (hUE : U * (C Q + C (∑ i, T i) * X) = E * U) :
    U = wordSeries 𝕜 T c ∧ E = effectiveSeries Q T d :=
  WeylLib.SchriefferWolff.eq_of_intertwines hQ hU h.constantCoeff_wordSeries (by simp) hE
    constantCoeff_effectiveSeries hUo (h.coeff_wordSeries_mem_offDiagonal hT) hEb
    (h.coeff_effectiveSeries_mem_blockDiagonal hT) hUE (h.intertwines hT)

end series

/-!

## D. Existence and uniqueness of the coefficients

-/

open Classical in
/-- The solution `(c l, d l)` of the recursion for the transfers `μ`, by recursion on the
length of the word `l`. -/
noncomputable def wordCoeff (μ : ι → 𝕜) : List ι → 𝕜 × 𝕜
  | [] => (1, 0)
  | i :: l =>
    if ((i :: l).map μ).sum = 0 then
      (0, (wordCoeff μ (i :: l).dropLast).1 - ∑ k : Fin ((i :: l).length - 1),
        (wordCoeff μ ((i :: l).take (k + 1))).2 * (wordCoeff μ ((i :: l).drop (k + 1))).1)
    else
      (((wordCoeff μ (i :: l).dropLast).1 - ∑ k : Fin ((i :: l).length - 1),
        (wordCoeff μ ((i :: l).take (k + 1))).2 * (wordCoeff μ ((i :: l).drop (k + 1))).1)
        / ((i :: l).map μ).sum, 0)
termination_by l => l.length
decreasing_by
  all_goals try have hk := k.isLt
  all_goals simp only [List.length_cons, List.length_dropLast, List.length_take,
    List.length_drop, Nat.add_sub_cancel] at *
  all_goals omega

open Classical in
lemma wordCoeff_cons (μ : ι → 𝕜) (i : ι) (l : List ι) :
    wordCoeff μ (i :: l) = if ((i :: l).map μ).sum = 0 then
      (0, wordRemainder (fun l => (wordCoeff μ l).1) (fun l => (wordCoeff μ l).2) (i :: l))
    else
      (wordRemainder (fun l => (wordCoeff μ l).1) (fun l => (wordCoeff μ l).2) (i :: l)
        / ((i :: l).map μ).sum, 0) := by
  rw [wordCoeff]
  simp only [wordRemainder]
  rw [← Fin.sum_univ_eq_sum_range
    (fun k => (wordCoeff μ ((i :: l).take (k + 1))).2 * (wordCoeff μ ((i :: l).drop (k + 1))).1)]

/-- The recursion has a solution. -/
theorem isWordCoeff_wordCoeff (μ : ι → 𝕜) :
    IsWordCoeff μ (fun l => (wordCoeff μ l).1) (fun l => (wordCoeff μ l).2) := by
  refine ⟨by rw [wordCoeff], fun l hl => ?_, fun l hM => ?_, fun l hl hM => ?_⟩
  · obtain ⟨i, l, rfl⟩ := List.exists_cons_of_ne_nil hl
    rw [wordCoeff_cons]
    split_ifs with hM
    · rw [mul_zero, zero_add]
    · rw [add_zero, mul_div_cancel₀ _ hM]
  · rcases l with _ | ⟨i, l⟩
    · rw [wordCoeff]
    · rw [wordCoeff_cons]
      split_ifs with h0
      exacts [absurd h0 hM, rfl]
  · obtain ⟨i, l, rfl⟩ := List.exists_cons_of_ne_nil hl
    rw [wordCoeff_cons]
    split_ifs
    rfl

theorem exists_isWordCoeff (μ : ι → 𝕜) : ∃ c d : List ι → 𝕜, IsWordCoeff μ c d :=
  ⟨_, _, isWordCoeff_wordCoeff μ⟩

/-- The recursion determines the coefficients of the similarity on every word and those
of the effective Hamiltonian on every non-empty word. -/
theorem IsWordCoeff.unique {μ : ι → 𝕜} {c d c' d' : List ι → 𝕜} (h : IsWordCoeff μ c d)
    (h' : IsWordCoeff μ c' d') (l : List ι) : c l = c' l ∧ (l ≠ [] → d l = d' l) := by
  induction hn : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    by_cases hl : l = []
    · subst hl
      exact ⟨h.nil.trans h'.nil.symm, fun hne => absurd rfl hne⟩
    have hpos : 0 < l.length := List.length_pos_iff.mpr hl
    have hR : wordRemainder c d l = wordRemainder c' d' l := by
      rw [wordRemainder, wordRemainder,
        (ih _ (by rw [List.length_dropLast]; omega) l.dropLast rfl).1]
      congr 1
      refine sum_congr rfl fun k hk => ?_
      have hk' := mem_range.mp hk
      have hne : l.take (k + 1) ≠ [] := by
        intro h0
        have := congrArg List.length h0
        rw [List.length_take, List.length_nil] at this
        omega
      rw [(ih _ (by rw [List.length_take]; omega) (l.take (k + 1)) rfl).2 hne,
        (ih _ (by rw [List.length_drop]; omega) (l.drop (k + 1)) rfl).1]
    have hs := h.step l hl
    have hs' := h'.step l hl
    rw [hR] at hs
    by_cases hM : (l.map μ).sum = 0
    · rw [hM, zero_mul, zero_add] at hs hs'
      exact ⟨(h.nonconserving l hl hM).trans (h'.nonconserving l hl hM).symm,
        fun _ => hs.trans hs'.symm⟩
    · rw [h.conserving l hM, add_zero] at hs
      rw [h'.conserving l hM, add_zero] at hs'
      exact ⟨mul_left_cancel₀ hM (hs.trans hs'.symm),
        fun _ => (h.conserving l hM).trans (h'.conserving l hM).symm⟩

theorem IsWordCoeff.unitary_similarity [StarRing A] [Fintype ι] {Q : A}
    {T : ι → A} {μ : ι → 𝕜} {c d : List ι → 𝕜} (h : IsWordCoeff μ c d)
    (split : IsSplit 𝕜 Q) (hT : ∀ i, HasEnergyTransfer Q (μ i) (T i))
    {U E : A⟦X⟧} (u : U * adjoint U = 1) (v : adjoint U * U = 1)
    (energy : constantCoeff E = Q) (blocks : ∀ n, coeff n E ∈ blockDiagonal 𝕜 Q)
    (flow : U * (C Q + C (∑ i, T i) * X) = E * U) :
    let B := wordSeries 𝕜 T c * adjoint U
    (∀ n, coeff n B ∈ blockDiagonal 𝕜 Q) ∧ B * U = wordSeries 𝕜 T c ∧
      ∃ D, B * D = 1 ∧ D * B = 1 ∧ B * E * D = effectiveSeries Q T d := by
  let W := wordSeries 𝕜 T c
  let H := C Q + C (∑ i, T i) * X
  let B := W * adjoint U
  have bu : B * U = W := by rw [show B = _ from rfl,mul_assoc,v,mul_one]
  have intertwine : B * E = effectiveSeries Q T d * B := by
    calc
      _ = B * (E * U) * adjoint U := by rw [mul_assoc B (E * U),mul_assoc E,u,mul_one]
      _ = B * U * H * adjoint U := by rw [← flow,← mul_assoc]
      _ = _ := by rw [bu,show W * H = _ from h.intertwines hT,mul_assoc]
  obtain ⟨V,vw,wv⟩ := exists_inverse_of_constantCoeff_eq_one (h.constantCoeff_wordSeries (T := T))
  have bd : B * (U * V) = 1 := by rw [← mul_assoc,bu]; exact wv
  refine ⟨blockDiagonal_of_intertwines split energy constantCoeff_effectiveSeries blocks
    (h.coeff_effectiveSeries_mem_blockDiagonal hT) intertwine,bu,U * V,bd,?_,?_⟩
  · rw [mul_assoc,← mul_assoc V,vw,one_mul,u]
  · change B * E * (U * V) = _
    rw [intertwine,mul_assoc,bd,mul_one]

inductive Bracket (I : Type*) where
  | term (i : I)
  | commutator (p q : Bracket I)

namespace Bracket
variable {I : Type*} [DecidableEq I]

def support : Bracket I → Finset I
  | term i => {i}
  | commutator p q => p.support ∪ q.support

def eval (T : I → A) : Bracket I → A
  | term i => T i
  | commutator p q => p.eval T * q.eval T - q.eval T * p.eval T

def transfer (μ : I → 𝕜) : Bracket I → 𝕜
  | term i => μ i
  | commutator p q => p.transfer μ + q.transfer μ

omit [DecidableEq I] in
theorem energy {Q : A} {T : I → A} {μ : I → 𝕜} (h : ∀ i, HasEnergyTransfer Q (μ i) (T i))
    (p : Bracket I) : HasEnergyTransfer Q (p.transfer μ) (p.eval T) := by
  induction p with
  | term i => exact h i
  | commutator p q hp hq =>
    have a := hp.mul hq
    have b := hq.mul hp
    rw [add_comm] at b
    rw [HasEnergyTransfer] at a b
    rw [HasEnergyTransfer,eval,transfer,map_sub,a,b,smul_sub]

theorem disjoint_commute (T : I → A) (p : Bracket I) (x : A)
    (h : ∀ i ∈ p.support, Commute (T i) x) : Commute (p.eval T) x := by
  induction p with
  | term i => exact h i (Finset.mem_singleton_self i)
  | commutator p q hp hq =>
    have a := hp fun i hi => h i (Finset.mem_union_left _ hi)
    have b := hq fun i hi => h i (Finset.mem_union_right _ hi)
    exact (a.mul_left b).sub_left (b.mul_left a)

theorem linked (T : I → A) (adj : I → I → Prop)
    (locality : ∀ i j, ¬ adj i j → Commute (T i) (T j))
    (p : Bracket I) (ne : p.eval T ≠ 0) : LinkedCluster.IsLinked adj p.support := by
  intro s t hs ht disj eq
  by_contra! sep
  have cross (a b : Bracket I) (ha : a.support ⊆ s) (hb : b.support ⊆ t) :
      Commute (a.eval T) (b.eval T) :=
    a.disjoint_commute T _ fun i hi => (b.disjoint_commute T _ fun j hj =>
      (locality i j (sep i (ha hi) j (hb hj))).symm).symm
  have side (a : Bracket I) (sub : a.support ⊆ s ∪ t) (nz : a.eval T ≠ 0) :
      a.support ⊆ s ∨ a.support ⊆ t := by
    induction a with
    | term i => simpa [support] using sub
    | commutator a b ha hb =>
      rw [eval,sub_ne_zero] at nz
      have na : a.eval T ≠ 0 := by intro h; simp [h] at nz
      have nb : b.eval T ≠ 0 := by intro h; simp [h] at nz
      rw [support,Finset.union_subset_iff] at sub
      rw [support]
      rcases ha sub.1 na with l|l <;> rcases hb sub.2 nb with r|r
      · exact Or.inl (Finset.union_subset l r)
      · exact (nz (cross a b l r).eq).elim
      · exact (nz (cross b a r l).symm.eq).elim
      · exact Or.inr (Finset.union_subset l r)
  obtain ⟨i,hi⟩ := hs
  obtain ⟨j,hj⟩ := ht
  have d := side p (by rw [eq]) ne
  rw [← eq] at d
  rcases d with l|r
  · exact Finset.disjoint_left.mp disj (l (Finset.mem_union_right _ hj)) hj
  · exact Finset.disjoint_left.mp disj hi (r (Finset.mem_union_left _ hi))

end Bracket

namespace Flow
noncomputable section

def charge (w : List ℤ) : ℝ := w.sum

def forcing (w : List ℤ) (F : List ℤ → ℝ → ℝ) (t : ℝ) (n : ℕ) : ℝ :=
  ∑ k : Fin n,
    let a := w.take (k.val + 1)
    let b := w.drop (k.val + 1)
    ((a.sum.sign : ℝ) - (b.sum.sign : ℝ)) * F a t * F b t

def source (w : List ℤ) (F : List ℤ → ℝ → ℝ) (t : ℝ) : ℝ :=
  forcing w F t (w.length - 1)

theorem source_commutators [Fintype ι] [Algebra ℝ A] (T : ι → A) (μ : ι → ℤ)
    (n : ℕ) (F : List ℤ → ℝ → ℝ) (t : ℝ) :
    let f := fun w : List ι => F (w.map μ) t
    let g := fun w : List ι => ((w.map μ).sum.sign : ℝ) * f w
    wordSum ℝ T (n+1) (fun w => source (w.map μ) F t) =
      ∑ k : Fin n, comm ℝ (wordSum ℝ T (k.val+1) g) (wordSum ℝ T (n-k.val) f) := by
  intro f g
  let a := fun k : Fin n => wordSum ℝ T (k.val+1) g
  let b := fun k : Fin n => wordSum ℝ T (n-k.val) f
  have rev : ∑ k, b k * a k = ∑ k : Fin n,
      wordSum ℝ T (k.val+1) f * wordSum ℝ T (n-k.val) g := by
    rw [← Equiv.sum_comp (Fin.revPerm (n := n)) (fun k => b k * a k)]
    apply sum_congr rfl
    intro k _
    change wordSum ℝ T (n-k.rev.val) f * wordSum ℝ T (k.rev.val+1) g = _
    rw [Fin.val_rev,show n - (n - (k.val + 1)) = k.val+1 by omega,
      show n - (k.val + 1) + 1 = n - k.val by omega]
  change _ = ∑ k, (a k * b k - b k * a k)
  rw [sum_sub_distrib,rev]
  have len (k : Fin n) : k.val+1+(n-k.val) = n+1 := by omega
  simp only [a,b,wordSum_mul T g f (len _),wordSum_mul T f g (len _),← map_sum,← map_sub]
  apply wordSum_congr
  intro l hl
  rw [source,List.length_map,hl,Nat.add_sub_cancel,forcing]
  simp only [Pi.sub_apply,Finset.sum_apply,
    ← sum_sub_distrib]
  apply sum_congr rfl
  intro k _
  simp only [f,g,List.map_take,List.map_drop]
  ring

def solve (a b : ℝ) (g : ℝ → ℝ) (t : ℝ) :=
  Real.exp (-a * t) * (b + ∫ x in (0 : ℝ)..t, Real.exp (a * x) * g x)

theorem solve_deriv (a b : ℝ) {g : ℝ → ℝ} (h : Continuous g) (t : ℝ) :
    HasDerivAt (solve a b g) (-a * solve a b g t + g t) t := by
  have c : Continuous (fun x => Real.exp (a * x) * g x) := by fun_prop
  have hi := intervalIntegral.integral_hasDerivAt_right (c.intervalIntegrable 0 t)
    c.aestronglyMeasurable.stronglyMeasurableAtFilter (c.continuousAt (x := t))
  have hd := ((hasDerivAt_id' t).const_mul (-a)).exp.mul (hi.const_add b)
  convert hd using 1
  · rfl
  unfold solve
  simp only [mul_one,neg_mul,Real.exp_neg]
  field_simp

theorem unique {a : ℝ} {g f h : ℝ → ℝ}
    (hf : ∀ t, HasDerivAt f (-a * f t + g t) t)
    (hh : ∀ t, HasDerivAt h (-a * h t + g t) t) (eq : f 0 = h 0) : f = h := by
  let d := fun t => Real.exp (a * t) * (f t - h t)
  have zero (t) : HasDerivAt d 0 t := by
    convert ((hasDerivAt_id' t).const_mul a).exp.mul ((hf t).sub (hh t)) using 1
    simp only [Pi.sub_apply]
    ring
  funext t
  have v := is_const_of_deriv_eq_zero (fun x => (zero x).differentiableAt)
    (fun x => (zero x).deriv) t 0
  simp [d,eq,Real.exp_ne_zero] at v
  exact sub_eq_zero.mp v

def initial (w : List ℤ) : ℝ := if w.length = 1 then 1 else 0

def coeff (w : List ℤ) : ℝ → ℝ :=
  solve |charge w| (initial w) (fun t => ∑ k : Fin (w.length - 1),
    let a := w.take (k.val + 1)
    let b := w.drop (k.val + 1)
    ((a.sum.sign : ℝ) - (b.sum.sign : ℝ)) * coeff a t * coeff b t)
termination_by w.length
decreasing_by
  all_goals simp_wf
  all_goals have := k.isLt; omega

def Solution (F : List ℤ → ℝ → ℝ) : Prop :=
  ∀ w, F w 0 = initial w ∧
    ∀ t, HasDerivAt (F w) (-|charge w| * F w t + source w F t) t

theorem solves : Solution coeff := by
  intro w
  induction w using WellFounded.induction (measure (fun l : List ℤ => l.length)).wf with
  | h w ih =>
    have c : Continuous (source w coeff) := by
      unfold source forcing
      apply continuous_finsetSum
      intro k _
      have l := ih (w.take (k.val + 1)) (by change _ < w.length; simp only [List.length_take]; omega)
      have r := ih (w.drop (k.val + 1)) (by change _ < w.length; simp only [List.length_drop]; omega)
      exact (continuous_const.mul (continuous_iff_continuousAt.mpr
        fun t => (l.2 t).continuousAt)).mul
        (continuous_iff_continuousAt.mpr fun t => (r.2 t).continuousAt)
    have eq : coeff w = solve |charge w| (initial w) (source w coeff) := by rw [coeff]; rfl
    rw [eq]
    exact ⟨by simp [solve],solve_deriv _ _ c⟩

theorem well_posed : ∃! F, Solution F := by
  refine ⟨coeff,solves,?_⟩
  intro F h
  funext w
  induction w using WellFounded.induction (measure (fun l : List ℤ => l.length)).wf with
  | h w ih =>
    have e : source w F = source w coeff := by
      funext t
      unfold source forcing
      apply Finset.sum_congr rfl
      intro k _
      dsimp
      rw [ih (w.take (k.val + 1)) (by change _ < w.length; simp only [List.length_take]; omega),
        ih (w.drop (k.val + 1)) (by change _ < w.length; simp only [List.length_drop]; omega)]
    have hd := (h w).2
    rw [e] at hd
    exact unique hd (solves w).2 ((h w).1.trans (solves w).1.symm)

end
end Flow

end WeylLib.SchriefferWolff
