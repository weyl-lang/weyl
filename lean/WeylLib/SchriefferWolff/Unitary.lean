import WeylLib.SchriefferWolff.EffectiveHamiltonian
import Mathlib.Algebra.Star.BigOperators
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Module.Basic
/-!

# Unitary block diagonalization and the Hermitian effective Hamiltonian

## i. Overview

For a Hermitian perturbed Hamiltonian `H = H₀ + ε H₁ + ⋯` the similarity that block
diagonalizes `H` can be chosen unitary, and the effective Hamiltonian is then Hermitian.
This is the form in which the Schrieffer–Wolff transformation is used: `W = exp S` with
`S` anti-Hermitian, and `E = W * H * W†`.

The unitary similarity is obtained from the similarity `U` of
`WeylLib.SchriefferWolff.BlockDiagonalization` by the polar decomposition. The series
`P = U * U†` is Hermitian with block-diagonal coefficients, it has a Hermitian square root
`R` with block-diagonal coefficients, and `W = R⁻¹ * U` is unitary with
`W * H = (R⁻¹ * E * R) * W`.

By `exists_blockDiagonal_intertwiner` every other unitary block diagonalization, in
particular the one with `S` off-diagonal, gives an effective Hamiltonian that differs
from this one by a block-diagonal similarity.

## ii. Key results

- `adjoint` : the coefficientwise adjoint of a formal power series.
- `exists_sqrt` : a Hermitian series `1 + ⋯` with block-diagonal coefficients has a
  Hermitian square root with block-diagonal coefficients.
- `exists_unitary_blockDiagonalization` : a Hermitian perturbed Hamiltonian has a unitary
  block diagonalization with a Hermitian effective Hamiltonian.

## iii. Table of contents

- A. The adjoint of a formal power series
- B. Series with block-diagonal coefficients
- C. The square root
- D. The unitary block diagonalization

## iv. References

- J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966).
- J. des Cloizeaux, Nucl. Phys. 20, 321 (1960).
- S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793 (2011).

-/

namespace WeylLib.SchriefferWolff

open PowerSeries Finset

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] [StarRing A]

/-!

## A. The adjoint of a formal power series

-/

/-- The adjoint of a formal power series, taken coefficient by coefficient. The expansion
parameter is real. -/
noncomputable def adjoint (F : A⟦X⟧) : A⟦X⟧ := mk fun n => star (coeff n F)

@[simp]
lemma coeff_adjoint (n : ℕ) (F : A⟦X⟧) : coeff n (adjoint F) = star (coeff n F) :=
  coeff_mk _ _

lemma constantCoeff_adjoint (F : A⟦X⟧) : constantCoeff (adjoint F) = star (constantCoeff F) := by
  rw [← coeff_zero_eq_constantCoeff_apply, coeff_adjoint, coeff_zero_eq_constantCoeff_apply]

@[simp]
lemma adjoint_adjoint (F : A⟦X⟧) : adjoint (adjoint F) = F := by
  ext n
  simp

lemma adjoint_one : adjoint (1 : A⟦X⟧) = 1 := by
  ext n
  rw [coeff_adjoint, coeff_one]
  split_ifs <;> simp

/-- The adjoint reverses products. -/
lemma adjoint_mul (F G : A⟦X⟧) : adjoint (F * G) = adjoint G * adjoint F := by
  ext n
  rw [coeff_adjoint, coeff_mul, coeff_mul, star_sum, ← Nat.sum_antidiagonal_swap]
  refine sum_congr rfl fun p _ => ?_
  simp [star_mul]

/-- The conjugate of a Hermitian series by any series is Hermitian. -/
lemma adjoint_conj {W H : A⟦X⟧} (hH : adjoint H = H) :
    adjoint (W * H * adjoint W) = W * H * adjoint W := by
  rw [adjoint_mul, adjoint_mul, adjoint_adjoint, hH, ← mul_assoc]

/-!

## B. Series with block-diagonal coefficients

-/

/-- The adjoint of a block-diagonal element is block-diagonal when the unperturbed
Hamiltonian is Hermitian. -/
lemma star_mem_blockDiagonal {H₀ X : A} (hH₀ : star H₀ = H₀) (hX : X ∈ blockDiagonal 𝕜 H₀) :
    star X ∈ blockDiagonal 𝕜 H₀ := by
  rw [mem_blockDiagonal_iff] at hX ⊢
  exact hH₀ ▸ commute_star_star.mpr hX

omit [StarRing A] in
/-- The product of two series with block-diagonal coefficients has block-diagonal
coefficients. -/
lemma coeff_mul_mem_blockDiagonal {H₀ : A} {F G : A⟦X⟧}
    (hF : ∀ n, coeff n F ∈ blockDiagonal 𝕜 H₀) (hG : ∀ n, coeff n G ∈ blockDiagonal 𝕜 H₀)
    (n : ℕ) : coeff n (F * G) ∈ blockDiagonal 𝕜 H₀ := by
  rw [coeff_mul]
  exact Submodule.sum_mem _ fun p _ => mul_mem_blockDiagonal (hF _) (hG _)

omit [StarRing A] in
/-- The inverse of a series `1 + ⋯` with block-diagonal coefficients has block-diagonal
coefficients. -/
lemma coeff_mem_blockDiagonal_of_mul_eq_one {H₀ : A} {R V : A⟦X⟧} (hR0 : constantCoeff R = 1)
    (hR : ∀ n, coeff n R ∈ blockDiagonal 𝕜 H₀) (h : R * V = 1) (n : ℕ) :
    coeff n V ∈ blockDiagonal 𝕜 H₀ := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    have e : coeff n V = coeff n (1 : A⟦X⟧) -
        ∑ k ∈ range n, coeff (k + 1) R * coeff (n - (k + 1)) V := by
      rw [← h, coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ
        (fun i j => coeff i R * coeff j V), sum_range_succ', Nat.sub_zero,
        coeff_zero_eq_constantCoeff_apply, hR0, one_mul]
      abel
    rw [e]
    refine Submodule.sub_mem _ ?_ (Submodule.sum_mem _ fun k hk =>
      mul_mem_blockDiagonal (hR _) (ih _ (by have := mem_range.mp hk; omega)))
    rw [coeff_one]
    split_ifs
    · exact one_mem_blockDiagonal H₀
    · exact Submodule.zero_mem _

/-!

## C. The square root

-/

/-- The coefficients of the square root `1 + ⋯` of the series with coefficients `p`,
whose zeroth coefficient is `1`. -/
noncomputable def sqrtCoeff (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]
    [Invertible (2 : 𝕜)] (p : ℕ → A) : ℕ → A
  | 0 => 1
  | n + 1 => (⅟2 : 𝕜) • (p (n + 1) -
      ∑ k : Fin n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k))
termination_by n => n
decreasing_by all_goals omega

section sqrt

variable [Invertible (2 : 𝕜)]

omit [StarRing A] in
lemma sqrtCoeff_zero (p : ℕ → A) : sqrtCoeff 𝕜 p 0 = 1 := by
  rw [sqrtCoeff]

omit [StarRing A] in
lemma sqrtCoeff_succ (p : ℕ → A) (n : ℕ) : sqrtCoeff 𝕜 p (n + 1) =
    (⅟2 : 𝕜) • (p (n + 1) - ∑ k ∈ range n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k)) := by
  rw [sqrtCoeff, sum_range]

omit [StarRing A] in
lemma sqrtCoeff_add_self (p : ℕ → A) (n : ℕ) :
    sqrtCoeff 𝕜 p (n + 1) + sqrtCoeff 𝕜 p (n + 1) =
      p (n + 1) - ∑ k ∈ range n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k) := by
  rw [sqrtCoeff_succ p n]
  exact invOf_two_smul_add_invOf_two_smul 𝕜 _

omit [StarRing A] in
lemma sqrtCoeff_mem_blockDiagonal {H₀ : A} {p : ℕ → A} (hp : ∀ n, p n ∈ blockDiagonal 𝕜 H₀)
    (n : ℕ) : sqrtCoeff 𝕜 p n ∈ blockDiagonal 𝕜 H₀ := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    cases n with
    | zero => rw [sqrtCoeff_zero]; exact one_mem_blockDiagonal H₀
    | succ n =>
      rw [sqrtCoeff_succ]
      exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hp _) (Submodule.sum_mem _ fun k hk =>
        mul_mem_blockDiagonal (ih _ (by have := mem_range.mp hk; omega)) (ih _ (by omega))))

lemma star_sqrtCoeff {p : ℕ → A} (hp : ∀ n, star (p n) = p n) (n : ℕ) :
    star (sqrtCoeff 𝕜 p n) = sqrtCoeff 𝕜 p n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    cases n with
    | zero => rw [sqrtCoeff_zero, star_one]
    | succ n =>
      have hx : star (p (n + 1) -
          ∑ k ∈ range n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k)) =
          p (n + 1) - ∑ k ∈ range n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k) := by
        rw [star_sub, hp, star_sum]
        congr 1
        refine (sum_congr rfl fun k hk => ?_).trans
          (sum_range_reflect (fun k => sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k)) n)
        have hk := mem_range.mp hk
        rw [star_mul, ih _ (by omega), ih _ (by omega)]
        congr 2 <;> omega
      have h2 := sqrtCoeff_add_self (𝕜 := 𝕜) p n
      have h3 : star (sqrtCoeff 𝕜 p (n + 1)) + star (sqrtCoeff 𝕜 p (n + 1)) =
          p (n + 1) - ∑ k ∈ range n, sqrtCoeff 𝕜 p (k + 1) * sqrtCoeff 𝕜 p (n - k) := by
        rw [← star_add, h2, hx]
      have h4 : star (sqrtCoeff 𝕜 p (n + 1)) - sqrtCoeff 𝕜 p (n + 1) +
          (star (sqrtCoeff 𝕜 p (n + 1)) - sqrtCoeff 𝕜 p (n + 1)) = 0 := by
        rw [sub_add_sub_comm, h3, h2, sub_self]
      have h5 := invOf_two_smul_add_invOf_two_smul 𝕜
        (star (sqrtCoeff 𝕜 p (n + 1)) - sqrtCoeff 𝕜 p (n + 1))
      rw [← smul_add, h4, smul_zero] at h5
      exact sub_eq_zero.mp h5.symm

omit [StarRing A] in
lemma mk_sqrtCoeff_mul_self {P : A⟦X⟧} (hP0 : constantCoeff P = 1) :
    mk (sqrtCoeff 𝕜 fun n => coeff n P) * mk (sqrtCoeff 𝕜 fun n => coeff n P) = P := by
  ext n
  cases n with
  | zero =>
    have h0 : constantCoeff (mk (sqrtCoeff 𝕜 fun n => coeff n P)) = 1 := by
      rw [← coeff_zero_eq_constantCoeff_apply, coeff_mk, sqrtCoeff_zero]
    simp only [coeff_zero_eq_constantCoeff_apply, map_mul, h0, hP0, mul_one]
  | succ n =>
    rw [coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ
      (fun i j => coeff i (mk (sqrtCoeff 𝕜 fun n => coeff n P)) *
        coeff j (mk (sqrtCoeff 𝕜 fun n => coeff n P))), sum_range_succ, sum_range_succ']
    simp only [coeff_mk, sqrtCoeff_zero, Nat.sub_self, Nat.sub_zero, mul_one, one_mul,
      Nat.add_sub_add_right]
    rw [add_assoc, sqrtCoeff_add_self]
    abel

/-- A Hermitian series `1 + ⋯` with block-diagonal coefficients has a Hermitian square
root `1 + ⋯` with block-diagonal coefficients. -/
lemma exists_sqrt {H₀ : A} {P : A⟦X⟧} (hP0 : constantCoeff P = 1)
    (hPb : ∀ n, coeff n P ∈ blockDiagonal 𝕜 H₀) (hPs : adjoint P = P) :
    ∃ R : A⟦X⟧, constantCoeff R = 1 ∧ (∀ n, coeff n R ∈ blockDiagonal 𝕜 H₀) ∧
      adjoint R = R ∧ R * R = P := by
  refine ⟨mk (sqrtCoeff 𝕜 fun n => coeff n P), ?_, fun n => ?_, ?_, mk_sqrtCoeff_mul_self hP0⟩
  · rw [← coeff_zero_eq_constantCoeff_apply, coeff_mk, sqrtCoeff_zero]
  · rw [coeff_mk]
    exact sqrtCoeff_mem_blockDiagonal hPb n
  · ext n
    rw [coeff_adjoint, coeff_mk]
    exact star_sqrtCoeff (fun k => by simpa using congrArg (coeff k) hPs) n

/-!

## D. The unitary block diagonalization

-/

/-- A Hermitian perturbed Hamiltonian whose unperturbed part splits the algebra has a
unitary block diagonalization `W`, and the effective Hamiltonian `E = W * H * W†` is
Hermitian with block-diagonal coefficients. -/
theorem exists_unitary_blockDiagonalization {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (hH : constantCoeff H = H₀) (hHs : adjoint H = H) :
    ∃ W E : A⟦X⟧, constantCoeff W = 1 ∧ W * adjoint W = 1 ∧ adjoint W * W = 1 ∧
      constantCoeff E = H₀ ∧ (∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) ∧ adjoint E = E ∧
      W * H = E * W := by
  have hH₀s : star H₀ = H₀ := by rw [← hH, ← constantCoeff_adjoint, hHs]
  obtain ⟨U, E, hU, hE, -, hEb, h⟩ := exists_blockDiagonalization hH₀ H hH
  obtain ⟨V, hVU, hUV⟩ := exists_inverse_of_constantCoeff_eq_one hU
  have hPE : U * adjoint U * adjoint E = E * (U * adjoint U) := by
    rw [mul_assoc, ← adjoint_mul, ← h, adjoint_mul, hHs, ← mul_assoc U H, h, mul_assoc E U]
  have hP0 : constantCoeff (U * adjoint U) = 1 := by
    rw [map_mul, constantCoeff_adjoint, hU, star_one, mul_one]
  have hPb := blockDiagonal_of_intertwines hH₀ (E := adjoint E) (E' := E)
    (by rw [constantCoeff_adjoint, hE, hH₀s]) hE
    (fun n => by rw [coeff_adjoint]; exact star_mem_blockDiagonal hH₀s (hEb n)) hEb hPE
  have hPs : adjoint (U * adjoint U) = U * adjoint U := by rw [adjoint_mul, adjoint_adjoint]
  obtain ⟨R, hR0, hRb, hRs, hRR⟩ := exists_sqrt hP0 hPb hPs
  obtain ⟨Q, hQR, hRQ⟩ := exists_inverse_of_constantCoeff_eq_one hR0
  have hQ0 : constantCoeff Q = 1 := by simpa [hR0] using congrArg constantCoeff hQR
  have hQs : adjoint Q = Q := by
    have hQR' : adjoint Q * R = 1 := by rw [← hRs, ← adjoint_mul, hRQ, adjoint_one]
    calc adjoint Q = adjoint Q * (R * Q) := by rw [hRQ, mul_one]
      _ = Q := by rw [← mul_assoc, hQR', one_mul]
  have hWW : Q * U * adjoint (Q * U) = 1 := by
    rw [adjoint_mul, hQs]
    calc Q * U * (adjoint U * Q) = Q * (U * adjoint U) * Q := by simp only [mul_assoc]
      _ = Q * (R * R) * Q := by rw [hRR]
      _ = Q * R * (R * Q) := by simp only [mul_assoc]
      _ = 1 := by rw [hQR, hRQ, mul_one]
  have hZW : V * R * (Q * U) = 1 :=
    calc V * R * (Q * U) = V * (R * Q) * U := by simp only [mul_assoc]
      _ = 1 := by rw [hRQ, mul_one, hVU]
  have hWs : adjoint (Q * U) = V * R :=
    calc adjoint (Q * U) = V * R * (Q * U) * adjoint (Q * U) := by rw [hZW, one_mul]
      _ = V * R := by rw [mul_assoc (V * R), hWW, mul_one]
  have hint : Q * U * H = Q * E * R * (Q * U) :=
    calc Q * U * H = Q * (U * H) := mul_assoc _ _ _
      _ = Q * (E * U) := by rw [h]
      _ = Q * E * (R * Q) * U := by rw [hRQ, mul_one, mul_assoc Q E U]
      _ = Q * E * R * (Q * U) := by simp only [mul_assoc]
  have hE' : Q * E * R = Q * U * H * adjoint (Q * U) := by
    rw [hint, mul_assoc (Q * E * R), hWW, mul_one]
  refine ⟨Q * U, Q * E * R, ?_, hWW, by rw [hWs, hZW], ?_,
    coeff_mul_mem_blockDiagonal (coeff_mul_mem_blockDiagonal
      (coeff_mem_blockDiagonal_of_mul_eq_one hR0 hRb hRQ) hEb) hRb, ?_, hint⟩
  · rw [map_mul, hQ0, hU, mul_one]
  · rw [map_mul, map_mul, hQ0, hE, hR0, one_mul, mul_one]
  · rw [hE']
    exact adjoint_conj hHs

end sqrt

end WeylLib.SchriefferWolff
