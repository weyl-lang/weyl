import WeylLib.SchriefferWolff.BlockDiagonalization
import Mathlib.RingTheory.PowerSeries.Inverse
/-!

# The effective Hamiltonian of a perturbed Hamiltonian

## i. Overview

`WeylLib.SchriefferWolff.BlockDiagonalization` shows that a perturbed Hamiltonian
`H = H₀ + ε H₁ + ⋯` satisfies `U * H = E * U` for a block-diagonal series `E` and a
similarity `U = 1 + ε U₁ + ⋯` with off-diagonal higher coefficients. This file shows three
properties of the pair `(U, E)` fixed by that condition, and one of all other choices.

The pair is unique. The coefficients of `U` and `E` up to order `n` depend only on the
coefficients of `H` up to order `n`, so a calculation carried to order `n` is not changed
by the higher orders of the perturbation. And `U` is invertible, so that `H` and `E` are
similar: `H = U⁻¹ * E * U`. Since `E` conserves the unperturbed energy, its restriction to
one block of `H₀` has the spectrum of `H` on the states that grow out of that block, to
every order in `ε`. Finally, any other block diagonalization of `H`, whatever condition
fixes its similarity, differs from this one by a block-diagonal similarity.

## ii. Key results

- `comm_coeff_succ_add_of_intertwines` : the equation fixing the coefficients at each order.
- `coeff_eq_of_intertwines` : order `n` of `U` and `E` is fixed by `H` up to order `n`.
- `eq_of_intertwines` : the pair `(U, E)` is unique.
- `exists_similar_blockDiagonal` : `H = V * E * U` with `V` the inverse of `U`.
- `exists_blockDiagonal_intertwiner` : two block diagonalizations differ by a block-diagonal
  similarity.

## iii. Table of contents

- A. The equation at each order
- B. Dependence on the orders of the perturbation and uniqueness
- C. Similarity of the perturbed and the effective Hamiltonian
- D. Independence of the choice of the similarity

## iv. References

- C. Bloch, Nucl. Phys. 6, 329 (1958).
- S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793 (2011).

-/

namespace WeylLib.SchriefferWolff

open PowerSeries Finset

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]

/-!

## A. The equation at each order

-/

/-- The coefficients of a similarity `U` and an effective Hamiltonian `E` of the perturbed
Hamiltonian `H` satisfy, at each order, an equation whose right-hand side contains lower
orders of `U` and `E` only. -/
lemma comm_coeff_succ_add_of_intertwines {H₀ : A} {U H E : A⟦X⟧} (hU : constantCoeff U = 1)
    (hH : constantCoeff H = H₀) (hE : constantCoeff E = H₀) (h : U * H = E * U) (n : ℕ) :
    comm 𝕜 H₀ (coeff (n + 1) U) + coeff (n + 1) E =
      ∑ k ∈ range (n + 1), coeff k U * coeff (n + 1 - k) H -
        ∑ k ∈ range n, coeff (k + 1) E * coeff (n - k) U := by
  have h1 : coeff (n + 1) (U * H) =
      ∑ k ∈ range (n + 1), coeff k U * coeff (n + 1 - k) H + coeff (n + 1) U * H₀ := by
    rw [coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => coeff i U * coeff j H),
      sum_range_succ]
    simp [hH]
  have h2 : coeff (n + 1) (E * U) =
      ∑ k ∈ range n, coeff (k + 1) E * coeff (n - k) U + coeff (n + 1) E +
        H₀ * coeff (n + 1) U := by
    rw [coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => coeff i E * coeff j U),
      sum_range_succ', sum_range_succ]
    simp [hU, hE]
  have h3 := congrArg (coeff (n + 1)) h
  rw [h1, h2] at h3
  rw [comm_apply, eq_sub_of_add_eq h3]
  abel

/-!

## B. Dependence on the orders of the perturbation and uniqueness

-/

/-- Two perturbed Hamiltonians that agree up to order `N` have the same similarity and
the same effective Hamiltonian up to order `N`. -/
theorem coeff_eq_of_intertwines {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {U U' H H' E E' : A⟦X⟧}
    (hU : constantCoeff U = 1) (hU' : constantCoeff U' = 1)
    (hH : constantCoeff H = H₀) (hH' : constantCoeff H' = H₀)
    (hE : constantCoeff E = H₀) (hE' : constantCoeff E' = H₀)
    (hUo : ∀ n, coeff (n + 1) U ∈ offDiagonal 𝕜 H₀)
    (hUo' : ∀ n, coeff (n + 1) U' ∈ offDiagonal 𝕜 H₀)
    (hEb : ∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) (hEb' : ∀ n, coeff n E' ∈ blockDiagonal 𝕜 H₀)
    (h : U * H = E * U) (h' : U' * H' = E' * U') (N : ℕ)
    (hN : ∀ k ≤ N, coeff k H = coeff k H') (n : ℕ) (hn : n ≤ N) :
    coeff n U = coeff n U' ∧ coeff n E = coeff n E' := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    cases n with
    | zero => simp [hU, hU', hE, hE']
    | succ n =>
      have e := comm_coeff_succ_add_of_intertwines (𝕜 := 𝕜) hU hH hE h n
      have e' := comm_coeff_succ_add_of_intertwines (𝕜 := 𝕜) hU' hH' hE' h' n
      have hR : ∑ k ∈ range (n + 1), coeff k U * coeff (n + 1 - k) H -
          ∑ k ∈ range n, coeff (k + 1) E * coeff (n - k) U =
          ∑ k ∈ range (n + 1), coeff k U' * coeff (n + 1 - k) H' -
            ∑ k ∈ range n, coeff (k + 1) E' * coeff (n - k) U' := by
        congr 1
        · refine sum_congr rfl fun k hk => ?_
          have hk := mem_range.mp hk
          rw [(ih k (by omega) (by omega)).1, hN (n + 1 - k) (by omega)]
        · refine sum_congr rfl fun k hk => ?_
          have hk := mem_range.mp hk
          rw [(ih (k + 1) (by omega) (by omega)).2, (ih (n - k) (by omega) (by omega)).1]
      have hd : comm 𝕜 H₀ (coeff (n + 1) U - coeff (n + 1) U') =
          coeff (n + 1) E' - coeff (n + 1) E := by
        rw [map_sub]
        exact sub_eq_sub_iff_add_eq_add.mpr (((e.trans hR).trans e'.symm).trans (add_comm _ _))
      have hz : comm 𝕜 H₀ (coeff (n + 1) U - coeff (n + 1) U') = 0 :=
        comm_eq_zero_of_mem_blockDiagonal hH₀ (hd ▸ Submodule.sub_mem _ (hEb' _) (hEb _))
      exact ⟨sub_eq_zero.mp (eq_zero_of_mem_offDiagonal_of_comm_eq_zero
        (Submodule.sub_mem _ (hUo n) (hUo' n)) hz), (sub_eq_zero.mp (hd.symm.trans hz)).symm⟩

/-- The similarity with off-diagonal higher coefficients and the effective Hamiltonian
of a perturbed Hamiltonian are unique. -/
theorem eq_of_intertwines {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {U U' H E E' : A⟦X⟧}
    (hU : constantCoeff U = 1) (hU' : constantCoeff U' = 1) (hH : constantCoeff H = H₀)
    (hE : constantCoeff E = H₀) (hE' : constantCoeff E' = H₀)
    (hUo : ∀ n, coeff (n + 1) U ∈ offDiagonal 𝕜 H₀)
    (hUo' : ∀ n, coeff (n + 1) U' ∈ offDiagonal 𝕜 H₀)
    (hEb : ∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) (hEb' : ∀ n, coeff n E' ∈ blockDiagonal 𝕜 H₀)
    (h : U * H = E * U) (h' : U' * H = E' * U') : U = U' ∧ E = E' :=
  ⟨PowerSeries.ext fun n => (coeff_eq_of_intertwines hH₀ hU hU' hH hH hE hE' hUo hUo' hEb hEb'
      h h' n (fun _ _ => rfl) n le_rfl).1,
    PowerSeries.ext fun n => (coeff_eq_of_intertwines hH₀ hU hU' hH hH hE hE' hUo hUo' hEb hEb'
      h h' n (fun _ _ => rfl) n le_rfl).2⟩

/-!

## C. Similarity of the perturbed and the effective Hamiltonian

-/

/-- A series starting with `1` has a two-sided inverse. -/
lemma exists_inverse_of_constantCoeff_eq_one {U : A⟦X⟧} (hU : constantCoeff U = 1) :
    ∃ V : A⟦X⟧, V * U = 1 ∧ U * V = 1 :=
  ⟨invOfUnit U 1, invOfUnit_mul U 1 (by simpa using hU), mul_invOfUnit U 1 (by simpa using hU)⟩

/-- A perturbed Hamiltonian whose unperturbed part splits the algebra is similar to a
block-diagonal effective Hamiltonian: `H = V * E * U` with `V` the inverse of `U`. -/
theorem exists_similar_blockDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (hH : constantCoeff H = H₀) :
    ∃ U V E : A⟦X⟧, V * U = 1 ∧ U * V = 1 ∧ constantCoeff E = H₀ ∧
      (∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) ∧ H = V * E * U := by
  obtain ⟨U, E, hU, hE, -, hEb, h⟩ := exists_blockDiagonalization hH₀ H hH
  obtain ⟨V, hVU, hUV⟩ := exists_inverse_of_constantCoeff_eq_one hU
  exact ⟨U, V, E, hVU, hUV, hE, hEb, by rw [mul_assoc, ← h, ← mul_assoc, hVU, one_mul]⟩

/-!

## D. Independence of the choice of the similarity

-/

/-- Two block diagonalizations of one perturbed Hamiltonian differ by a similarity with
block-diagonal coefficients. The effective Hamiltonians of different choices of the
similarity, such as the one with off-diagonal coefficients and the unitary one, therefore
have the same spectrum inside every block. -/
theorem exists_blockDiagonal_intertwiner {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {U U' H E E' : A⟦X⟧}
    (hU : constantCoeff U = 1) (hU' : constantCoeff U' = 1)
    (hE : constantCoeff E = H₀) (hE' : constantCoeff E' = H₀)
    (hEb : ∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) (hEb' : ∀ n, coeff n E' ∈ blockDiagonal 𝕜 H₀)
    (h : U * H = E * U) (h' : U' * H = E' * U') :
    ∃ T : A⟦X⟧, constantCoeff T = 1 ∧ (∀ n, coeff n T ∈ blockDiagonal 𝕜 H₀) ∧
      T * E = E' * T ∧ U' = T * U := by
  obtain ⟨V, hVU, hUV⟩ := exists_inverse_of_constantCoeff_eq_one hU
  have hV : constantCoeff V = 1 := by simpa [hU] using congrArg constantCoeff hVU
  have hHV : H * V = V * E :=
    calc H * V = V * U * H * V := by rw [hVU, one_mul]
      _ = V * (U * H) * V := by rw [mul_assoc V U H]
      _ = V * (E * U) * V := by rw [h]
      _ = V * E * (U * V) := by simp only [mul_assoc]
      _ = V * E := by rw [hUV, mul_one]
  have hT : U' * V * E = E' * (U' * V) := by
    rw [mul_assoc U' V E, ← hHV, ← mul_assoc U' H V, h', mul_assoc E' U' V]
  exact ⟨U' * V, by rw [map_mul, hU', hV, mul_one],
    blockDiagonal_of_intertwines hH₀ hE hE' hEb hEb' hT, hT, by rw [mul_assoc, hVU, mul_one]⟩

end WeylLib.SchriefferWolff
