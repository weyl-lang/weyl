import Mathlib.Algebra.Algebra.Bilinear
import Mathlib.LinearAlgebra.Eigenspace.Basic
/-!

# The homological equation of the Schrieffer–Wolff transformation

## i. Overview

A Schrieffer–Wolff transformation removes, order by order, the part of a perturbation
that changes the unperturbed energy. Every order asks for the solution `S` of the
homological equation `H₀ * S - S * H₀ = X`, where `X` is the part of the previous orders that does
not commute with the unperturbed Hamiltonian `H₀`.

This file works in an associative algebra `A` over a field `𝕜`. An element `X` has energy
transfer `m` when `H₀ * X - X * H₀ = m • X`: applied to a state of unperturbed energy `E` it gives
a state of energy `E + m`. The block-diagonal elements are those of energy transfer zero,
and the off-diagonal elements are the sums of elements of non-zero energy transfer.

No assumption is made on the kind of degrees of freedom: the statements hold for spins,
fermions, bosons and their mixtures alike, since they only use the decomposition of the
perturbation into elements of definite energy transfer.

## ii. Key results

- `comm` : the commutator with the unperturbed Hamiltonian as a linear map.
- `HasEnergyTransfer` : the proposition `H₀ * X - X * H₀ = m • X`.
- `HasEnergyTransfer.mul` : energy transfers add under products.
- `blockDiagonal`, `offDiagonal` : the two submodules of `A` defined by `H₀`.
- `disjoint_blockDiagonal_offDiagonal` : they intersect trivially.
- `existsUnique_homological` : for off-diagonal `X` the homological equation
  `H₀ * S - S * H₀ = X` has exactly one off-diagonal solution.

## iii. Table of contents

- A. The commutator with the unperturbed Hamiltonian
- B. Energy transfer
- C. Block-diagonal and off-diagonal elements
- D. The homological equation

## iv. References

- J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966).
- S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793 (2011).

-/

namespace WeylLib.SchriefferWolff

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]

/-!

## A. The commutator with the unperturbed Hamiltonian

-/

/-- The commutator `X ↦ H₀ * X - X * H₀` with the unperturbed Hamiltonian `H₀`, as a
linear map. -/
def comm (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (H₀ : A) : Module.End 𝕜 A :=
  LinearMap.mulLeft 𝕜 H₀ - LinearMap.mulRight 𝕜 H₀

@[simp]
lemma comm_apply (H₀ X : A) : comm 𝕜 H₀ X = H₀ * X - X * H₀ := rfl

/-- The commutator with the unperturbed Hamiltonian is a derivation. -/
lemma comm_mul (H₀ X Y : A) :
    comm 𝕜 H₀ (X * Y) = comm 𝕜 H₀ X * Y + X * comm 𝕜 H₀ Y := by
  simp only [comm_apply]
  noncomm_ring

/-!

## B. Energy transfer

-/

/-- The element `X` changes the unperturbed energy by `m`: it is an eigenvector of the
commutator with the unperturbed Hamiltonian `H₀` with eigenvalue `m`. -/
def HasEnergyTransfer (H₀ : A) (m : 𝕜) (X : A) : Prop := comm 𝕜 H₀ X = m • X

lemma hasEnergyTransfer_iff_mem_eigenspace (H₀ : A) (m : 𝕜) (X : A) :
    HasEnergyTransfer H₀ m X ↔ X ∈ (comm 𝕜 H₀).eigenspace m := by
  rw [Module.End.mem_eigenspace_iff, HasEnergyTransfer]

/-- An element has energy transfer zero exactly when it commutes with the unperturbed
Hamiltonian. -/
lemma hasEnergyTransfer_zero_iff (H₀ X : A) :
    HasEnergyTransfer H₀ (0 : 𝕜) X ↔ Commute H₀ X := by
  rw [HasEnergyTransfer, zero_smul, comm_apply, sub_eq_zero, Commute, SemiconjBy]

lemma hasEnergyTransfer_self (H₀ : A) : HasEnergyTransfer H₀ (0 : 𝕜) H₀ :=
  (hasEnergyTransfer_zero_iff H₀ H₀).mpr (Commute.refl H₀)

/-- Energy transfers add under products. -/
lemma HasEnergyTransfer.mul {H₀ X Y : A} {m n : 𝕜} (hX : HasEnergyTransfer H₀ m X)
    (hY : HasEnergyTransfer H₀ n Y) : HasEnergyTransfer H₀ (m + n) (X * Y) := by
  rw [HasEnergyTransfer, comm_mul, hX, hY, smul_mul_assoc, mul_smul_comm, add_smul]

/-- Energy transfers add under commutators. -/
lemma HasEnergyTransfer.commutator {H₀ X Y : A} {m n : 𝕜} (hX : HasEnergyTransfer H₀ m X)
    (hY : HasEnergyTransfer H₀ n Y) : HasEnergyTransfer H₀ (m + n) (X * Y - Y * X) := by
  have h := hX.mul hY
  have h' := hY.mul hX
  rw [HasEnergyTransfer] at h h' ⊢
  rw [map_sub, h, h', add_comm n m, smul_sub]

/-- Dividing an element of non-zero energy transfer by that transfer solves the
homological equation for it. -/
lemma HasEnergyTransfer.comm_inv_smul {H₀ X : A} {m : 𝕜} (hX : HasEnergyTransfer H₀ m X)
    (hm : m ≠ 0) : comm 𝕜 H₀ (m⁻¹ • X) = X := by
  rw [map_smul, hX, smul_smul, inv_mul_cancel₀ hm, one_smul]

/-!

## C. Block-diagonal and off-diagonal elements

-/

/-- The elements that conserve the unperturbed energy. -/
def blockDiagonal (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (H₀ : A) :
    Submodule 𝕜 A :=
  (comm 𝕜 H₀).eigenspace 0

/-- The sums of elements that change the unperturbed energy by a non-zero amount. -/
def offDiagonal (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (H₀ : A) :
    Submodule 𝕜 A :=
  ⨆ (m : 𝕜) (_ : m ≠ 0), (comm 𝕜 H₀).eigenspace m

lemma mem_blockDiagonal_iff (H₀ X : A) : X ∈ blockDiagonal 𝕜 H₀ ↔ Commute H₀ X := by
  rw [blockDiagonal, ← hasEnergyTransfer_iff_mem_eigenspace, hasEnergyTransfer_zero_iff]

lemma mem_blockDiagonal_iff_comm_eq_zero (H₀ X : A) :
    X ∈ blockDiagonal 𝕜 H₀ ↔ comm 𝕜 H₀ X = 0 := by
  rw [blockDiagonal, Module.End.mem_eigenspace_iff, zero_smul]

lemma HasEnergyTransfer.mem_offDiagonal {H₀ X : A} {m : 𝕜} (hX : HasEnergyTransfer H₀ m X)
    (hm : m ≠ 0) : X ∈ offDiagonal 𝕜 H₀ :=
  Submodule.mem_iSup_of_mem m <| Submodule.mem_iSup_of_mem hm <|
    (hasEnergyTransfer_iff_mem_eigenspace H₀ m X).mp hX

/-- An element cannot both conserve the unperturbed energy and be a sum of elements that
change it. -/
lemma disjoint_blockDiagonal_offDiagonal (H₀ : A) :
    Disjoint (blockDiagonal 𝕜 H₀) (offDiagonal 𝕜 H₀) :=
  (comm 𝕜 H₀).eigenspaces_iSupIndep 0

/-- The only off-diagonal element commuting with the unperturbed Hamiltonian is zero. -/
lemma eq_zero_of_mem_offDiagonal_of_comm_eq_zero {H₀ S : A} (hS : S ∈ offDiagonal 𝕜 H₀)
    (h : comm 𝕜 H₀ S = 0) : S = 0 :=
  (Submodule.disjoint_def.mp (disjoint_blockDiagonal_offDiagonal H₀)) S
    ((mem_blockDiagonal_iff_comm_eq_zero H₀ S).mpr h) hS

/-!

## D. The homological equation

-/

/-- Every off-diagonal element is the commutator of the unperturbed Hamiltonian with an
off-diagonal element. -/
lemma exists_comm_eq_of_mem_offDiagonal {H₀ X : A} (hX : X ∈ offDiagonal 𝕜 H₀) :
    ∃ S ∈ offDiagonal 𝕜 H₀, comm 𝕜 H₀ S = X := by
  induction hX using Submodule.iSup_induction' with
  | mem m x hx =>
    induction hx using Submodule.iSup_induction' with
    | mem hm y hy =>
      have hT : HasEnergyTransfer H₀ m y := (hasEnergyTransfer_iff_mem_eigenspace H₀ m y).mpr hy
      exact ⟨m⁻¹ • y, Submodule.smul_mem _ _ (hT.mem_offDiagonal hm), hT.comm_inv_smul hm⟩
    | zero => exact ⟨0, Submodule.zero_mem _, map_zero _⟩
    | add y z _ _ hy hz =>
      obtain ⟨S, hS, hSy⟩ := hy
      obtain ⟨T, hT, hTz⟩ := hz
      exact ⟨S + T, Submodule.add_mem _ hS hT, by rw [map_add, hSy, hTz]⟩
  | zero => exact ⟨0, Submodule.zero_mem _, map_zero _⟩
  | add y z _ _ hy hz =>
    obtain ⟨S, hS, hSy⟩ := hy
    obtain ⟨T, hT, hTz⟩ := hz
    exact ⟨S + T, Submodule.add_mem _ hS hT, by rw [map_add, hSy, hTz]⟩

/-- The homological equation of the Schrieffer–Wolff transformation: for an off-diagonal
element `X` there is exactly one off-diagonal generator `S` with `H₀ * S - S * H₀ = X`. -/
theorem existsUnique_homological {H₀ X : A} (hX : X ∈ offDiagonal 𝕜 H₀) :
    ∃! S, S ∈ offDiagonal 𝕜 H₀ ∧ H₀ * S - S * H₀ = X := by
  obtain ⟨S, hS, hSX⟩ := exists_comm_eq_of_mem_offDiagonal hX
  refine ⟨S, ⟨hS, hSX⟩, fun T hT => ?_⟩
  have h : comm 𝕜 H₀ (T - S) = 0 := by rw [map_sub, hSX, comm_apply, hT.2, sub_self]
  exact sub_eq_zero.mp
    (eq_zero_of_mem_offDiagonal_of_comm_eq_zero (Submodule.sub_mem _ hT.1 hS) h)

end WeylLib.SchriefferWolff
