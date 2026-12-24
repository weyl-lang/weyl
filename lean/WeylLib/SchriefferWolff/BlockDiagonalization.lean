import WeylLib.SchriefferWolff.Homological
import Mathlib.RingTheory.PowerSeries.Basic
import Mathlib.Algebra.BigOperators.NatAntidiagonal
import Mathlib.Algebra.BigOperators.Fin
/-!

# Block diagonalization to every order in the perturbation

## i. Overview

Let `H = H₀ + ε H₁ + ε² H₂ + ⋯` be a formal power series with coefficients in an
associative algebra `A`, and suppose every element of `A` is the sum of an element that
conserves the unperturbed energy and elements that change it by non-zero amounts. This
file shows that `H` is similar, order by order, to a series `E` whose coefficients all
conserve the unperturbed energy: there is a series `U = 1 + ε U₁ + ⋯` with `U * H = E * U`.
The series `E` is the effective Hamiltonian, and its restriction to one block of `H₀` has
the spectrum of `H` on the corresponding states, to every order.

The coefficients of `U` and `E` are found one order at a time. At order `n` the lower
orders give an element `R`, and one solves `H₀ * Uₙ - Uₙ * H₀ + Eₙ = R` with `Uₙ`
off-diagonal and `Eₙ` block-diagonal, which is the homological equation.

The effective Hamiltonian is not unique: a different choice of the similarity gives a
different `E`. The file shows that this is the only freedom. Two block-diagonal series
related by a similarity `W = 1 + ⋯` are related by a block-diagonal one, so the spectra
inside every block agree whichever choice is made, in particular the unitary choice
`U = exp S` with `S` off-diagonal.

## ii. Key results

- `IsSplit` : every element is the sum of a block-diagonal and an off-diagonal one.
- `exists_comm_add_eq` : the equation solved at each order.
- `diagonalizer` : the coefficients of `U` and `E`.
- `exists_blockDiagonalization` : `U * H = E * U` with `E` block-diagonal.
- `blockDiagonal_of_intertwines` : a similarity between two block-diagonal series is
  block-diagonal.

## iii. Table of contents

- A. Splitting into block-diagonal and off-diagonal parts
- B. The coefficients of the similarity and of the effective Hamiltonian
- C. Existence of the block diagonalization
- D. Uniqueness up to a block-diagonal similarity

## iv. References

- J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966).
- C. Bloch, Nucl. Phys. 6, 329 (1958).
- S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793 (2011).

-/

namespace WeylLib.SchriefferWolff

open PowerSeries Finset

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]

/-!

## A. Splitting into block-diagonal and off-diagonal parts

-/

/-- Every element is the sum of an element conserving the unperturbed energy and of
elements changing it by non-zero amounts. This holds when the commutator with the
unperturbed Hamiltonian `H₀` is diagonalizable, for instance on the algebra generated
by `H₀` and perturbations of finitely many definite energy transfers. -/
def IsSplit (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (H₀ : A) : Prop :=
  blockDiagonal 𝕜 H₀ ⊔ offDiagonal 𝕜 H₀ = ⊤

lemma one_mem_blockDiagonal (H₀ : A) : (1 : A) ∈ blockDiagonal 𝕜 H₀ :=
  (mem_blockDiagonal_iff H₀ 1).mpr (Commute.one_right H₀)

lemma self_mem_blockDiagonal (H₀ : A) : H₀ ∈ blockDiagonal 𝕜 H₀ :=
  (mem_blockDiagonal_iff H₀ H₀).mpr (Commute.refl H₀)

/-- Block-diagonal elements are closed under products. -/
lemma mul_mem_blockDiagonal {H₀ X Y : A} (hX : X ∈ blockDiagonal 𝕜 H₀)
    (hY : Y ∈ blockDiagonal 𝕜 H₀) : X * Y ∈ blockDiagonal 𝕜 H₀ := by
  rw [mem_blockDiagonal_iff] at hX hY ⊢
  exact hX.mul_right hY

/-- The commutator with the unperturbed Hamiltonian maps off-diagonal elements to
off-diagonal elements. -/
lemma comm_mem_offDiagonal_of_mem {H₀ X : A} (hX : X ∈ offDiagonal 𝕜 H₀) :
    comm 𝕜 H₀ X ∈ offDiagonal 𝕜 H₀ := by
  induction hX using Submodule.iSup_induction' with
  | mem m x hx =>
    induction hx using Submodule.iSup_induction' with
    | mem hm y hy =>
      have hT : HasEnergyTransfer H₀ m y := (hasEnergyTransfer_iff_mem_eigenspace H₀ m y).mpr hy
      rw [hT]
      exact Submodule.smul_mem _ _ (hT.mem_offDiagonal hm)
    | zero => simp
    | add y z _ _ hy hz => rw [map_add]; exact Submodule.add_mem _ hy hz
  | zero => simp
  | add y z _ _ hy hz => rw [map_add]; exact Submodule.add_mem _ hy hz

/-- When the algebra splits, every commutator with the unperturbed Hamiltonian is
off-diagonal. -/
lemma comm_mem_offDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (X : A) :
    comm 𝕜 H₀ X ∈ offDiagonal 𝕜 H₀ := by
  have hX : X ∈ blockDiagonal 𝕜 H₀ ⊔ offDiagonal 𝕜 H₀ := hH₀ ▸ Submodule.mem_top
  obtain ⟨b, hb, o, ho, rfl⟩ := Submodule.mem_sup.mp hX
  rw [map_add, (mem_blockDiagonal_iff_comm_eq_zero H₀ b).mp hb, zero_add]
  exact comm_mem_offDiagonal_of_mem ho

/-- The equation solved at each order: every `R` is the commutator of the unperturbed
Hamiltonian with an off-diagonal element plus a block-diagonal element. -/
lemma exists_comm_add_eq {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (R : A) :
    ∃ p : A × A, p.1 ∈ offDiagonal 𝕜 H₀ ∧ p.2 ∈ blockDiagonal 𝕜 H₀ ∧
      comm 𝕜 H₀ p.1 + p.2 = R := by
  have hR : R ∈ blockDiagonal 𝕜 H₀ ⊔ offDiagonal 𝕜 H₀ := hH₀ ▸ Submodule.mem_top
  obtain ⟨b, hb, o, ho, rfl⟩ := Submodule.mem_sup.mp hR
  obtain ⟨S, hS, rfl⟩ := exists_comm_eq_of_mem_offDiagonal ho
  exact ⟨(S, b), hS, hb, add_comm _ _⟩

/-- A block-diagonal element that is a commutator with the unperturbed Hamiltonian
vanishes. -/
lemma comm_eq_zero_of_mem_blockDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {X : A}
    (hX : comm 𝕜 H₀ X ∈ blockDiagonal 𝕜 H₀) : comm 𝕜 H₀ X = 0 :=
  (Submodule.disjoint_def.mp (disjoint_blockDiagonal_offDiagonal H₀)) _ hX
    (comm_mem_offDiagonal hH₀ X)

/-!

## B. The coefficients of the similarity and of the effective Hamiltonian

-/

/-- The coefficients `(Uₙ, Eₙ)` of the similarity and of the effective Hamiltonian for
the perturbed Hamiltonian with coefficients `h`, whose zeroth coefficient is the
unperturbed Hamiltonian `H₀`. -/
noncomputable def diagonalizer {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (h : ℕ → A) : ℕ → A × A
  | 0 => (1, H₀)
  | n + 1 =>
    Classical.choose (exists_comm_add_eq hH₀
      (∑ i : Fin (n + 1), (diagonalizer hH₀ h i).1 * h (n + 1 - i) -
        ∑ i : Fin n, (diagonalizer hH₀ h (i + 1)).2 * (diagonalizer hH₀ h (n - i)).1))
termination_by n => n
decreasing_by all_goals omega

lemma diagonalizer_zero {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (h : ℕ → A) :
    diagonalizer hH₀ h 0 = (1, H₀) := by
  rw [diagonalizer]

/-- The equation the coefficients satisfy at each order. -/
lemma comm_diagonalizer_succ {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (h : ℕ → A) (n : ℕ) :
    comm 𝕜 H₀ (diagonalizer hH₀ h (n + 1)).1 + (diagonalizer hH₀ h (n + 1)).2 =
      ∑ i ∈ range (n + 1), (diagonalizer hH₀ h i).1 * h (n + 1 - i) -
        ∑ i ∈ range n, (diagonalizer hH₀ h (i + 1)).2 * (diagonalizer hH₀ h (n - i)).1 := by
  rw [diagonalizer, sum_range, sum_range]
  exact (Classical.choose_spec (exists_comm_add_eq hH₀ _)).2.2

lemma diagonalizer_snd_mem_blockDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (h : ℕ → A) (n : ℕ) :
    (diagonalizer hH₀ h n).2 ∈ blockDiagonal 𝕜 H₀ := by
  cases n with
  | zero => rw [diagonalizer_zero]; exact self_mem_blockDiagonal H₀
  | succ n =>
    rw [diagonalizer]
    exact (Classical.choose_spec (exists_comm_add_eq hH₀ _)).2.1

lemma diagonalizer_fst_mem_offDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (h : ℕ → A) (n : ℕ) :
    (diagonalizer hH₀ h (n + 1)).1 ∈ offDiagonal 𝕜 H₀ := by
  rw [diagonalizer]
  exact (Classical.choose_spec (exists_comm_add_eq hH₀ _)).1

/-!

## C. Existence of the block diagonalization

-/

/-- The similarity `U` and the effective Hamiltonian `E` agree with the perturbed
Hamiltonian at one order. -/
lemma coeff_diagonalizer_intertwines {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (hH : constantCoeff H = H₀) (n : ℕ) :
    coeff n (mk (fun k => (diagonalizer hH₀ (fun j => coeff j H) k).1) * H) =
      coeff n (mk (fun k => (diagonalizer hH₀ (fun j => coeff j H) k).2) *
        mk (fun k => (diagonalizer hH₀ (fun j => coeff j H) k).1)) := by
  rw [coeff_mul, coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ
    (fun i j => coeff i (mk _) * coeff j H), Nat.sum_antidiagonal_eq_sum_range_succ
    (fun i j => coeff i (mk _) * coeff j (mk _))]
  simp only [coeff_mk]
  cases n with
  | zero => simp [diagonalizer_zero, ← hH, coeff_zero_eq_constantCoeff_apply]
  | succ n =>
    have key := comm_diagonalizer_succ hH₀ (fun j => coeff j H) n
    conv_lhs => rw [sum_range_succ]
    conv_rhs => rw [sum_range_succ', sum_range_succ]
    simp only [Nat.sub_self, Nat.sub_zero, Nat.add_sub_add_right, diagonalizer_zero, mul_one,
      coeff_zero_eq_constantCoeff_apply, hH]
    rw [comm_apply, sub_add_eq_add_sub, sub_eq_sub_iff_add_eq_add] at key
    rw [← key]
    abel

/-- Block diagonalization to every order: a perturbed Hamiltonian `H` whose unperturbed
part `H₀` splits the algebra is similar to an effective Hamiltonian `E` all of whose
coefficients conserve the unperturbed energy. The similarity `U` starts with `1` and its
higher coefficients are off-diagonal. -/
theorem exists_blockDiagonalization {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (hH : constantCoeff H = H₀) :
    ∃ U E : A⟦X⟧, constantCoeff U = 1 ∧ constantCoeff E = H₀ ∧
      (∀ n, coeff (n + 1) U ∈ offDiagonal 𝕜 H₀) ∧ (∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) ∧
      U * H = E * U := by
  refine ⟨mk (fun k => (diagonalizer hH₀ (fun j => coeff j H) k).1),
    mk (fun k => (diagonalizer hH₀ (fun j => coeff j H) k).2), ?_, ?_, fun n => ?_, fun n => ?_,
    PowerSeries.ext (coeff_diagonalizer_intertwines hH₀ H hH)⟩
  · rw [← coeff_zero_eq_constantCoeff_apply, coeff_mk, diagonalizer_zero]
  · rw [← coeff_zero_eq_constantCoeff_apply, coeff_mk, diagonalizer_zero]
  · rw [coeff_mk]
    exact diagonalizer_fst_mem_offDiagonal hH₀ _ n
  · rw [coeff_mk]
    exact diagonalizer_snd_mem_blockDiagonal hH₀ _ n

/-!

## D. Uniqueness up to a block-diagonal similarity

-/

/-- The commutator of the unperturbed Hamiltonian with a coefficient of a similarity
between two series, in terms of the lower coefficients. -/
lemma comm_coeff_of_intertwines {H₀ : A} {W E E' : A⟦X⟧} (hE : constantCoeff E = H₀)
    (hE' : constantCoeff E' = H₀) (hW : W * E = E' * W) (n : ℕ) :
    comm 𝕜 H₀ (coeff n W) = ∑ k ∈ range n, coeff k W * coeff (n - k) E -
      ∑ k ∈ range n, coeff (k + 1) E' * coeff (n - (k + 1)) W := by
  have h := congrArg (coeff n) hW
  rw [coeff_mul, coeff_mul, Nat.sum_antidiagonal_eq_sum_range_succ
    (fun i j => coeff i W * coeff j E), Nat.sum_antidiagonal_eq_sum_range_succ
    (fun i j => coeff i E' * coeff j W), sum_range_succ, sum_range_succ'] at h
  simp only [Nat.sub_self, Nat.sub_zero, coeff_zero_eq_constantCoeff_apply, hE, hE'] at h
  rw [comm_apply, sub_eq_sub_iff_add_eq_add, add_comm, h, add_comm]

/-- A similarity `W = 1 + ⋯` between two block-diagonal series with the same unperturbed
part is block-diagonal: two effective Hamiltonians of the same perturbed Hamiltonian have
the same spectrum inside every block. -/
theorem blockDiagonal_of_intertwines {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {W E E' : A⟦X⟧}
    (hE : constantCoeff E = H₀) (hE' : constantCoeff E' = H₀)
    (hEb : ∀ n, coeff n E ∈ blockDiagonal 𝕜 H₀) (hEb' : ∀ n, coeff n E' ∈ blockDiagonal 𝕜 H₀)
    (hW : W * E = E' * W) (n : ℕ) : coeff n W ∈ blockDiagonal 𝕜 H₀ := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    rw [mem_blockDiagonal_iff_comm_eq_zero]
    refine comm_eq_zero_of_mem_blockDiagonal hH₀ ?_
    rw [comm_coeff_of_intertwines hE hE' hW n]
    refine Submodule.sub_mem _ (Submodule.sum_mem _ fun k hk => ?_)
      (Submodule.sum_mem _ fun k hk => ?_)
    · exact mul_mem_blockDiagonal (ih k (mem_range.mp hk)) (hEb _)
    · exact mul_mem_blockDiagonal (hEb' _) (ih _ (by have := mem_range.mp hk; omega))

end WeylLib.SchriefferWolff
