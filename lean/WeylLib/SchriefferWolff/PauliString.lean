import WeylLib.SchriefferWolff.Stabilizer
import Mathlib.Algebra.CharP.Two
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.ZMod.Basic
/-!

# Pauli strings and the symplectic form

## i. Overview

A Pauli string on qubits labelled by `ι` is recorded by two families of bits: `x i` says
whether the string flips qubit `i`, and `z i` whether it weights qubit `i` by its sign.
The string with bits `(x, z)` is the matrix `X ^ x * Z ^ z` on the computational basis
`ι → ZMod 2`, that is `|b⟩ ↦ (-1) ^ (z ⬝ᵥ b) |b + x⟩`.

Two Pauli strings commute or anticommute according to the symplectic form
`z ⬝ᵥ x' + z' ⬝ᵥ x` of their bits. The selection rule of
`WeylLib.SchriefferWolff.Stabilizer` therefore applies to stabilizers and perturbations
given by their bits: the energy transfers of a Pauli string are read off from the number of
stabilizers that are not orthogonal to it.

The string `X ^ x * Z ^ z` squares to `(-1) ^ (z ⬝ᵥ x)`. A stabilizer is such a string
times a phase `c` with `c * c = (-1) ^ (z ⬝ᵥ x)`, which makes it an involution: `c = ± 1`
when `z ⬝ᵥ x = 0`, and a square root of `-1` otherwise, as for the Pauli matrix `Y`.

## ii. Key results

- `pauliString` : the matrix of the Pauli string with given bits.
- `pauliString_mul` : the product of two Pauli strings.
- `commutesUpToSign_pauliString` : Pauli strings commute or anticommute according to the
  symplectic form.
- `exists_hasEnergyTransfer_pauliString` : the selection rule of a stabilizer Hamiltonian
  for Pauli strings given by their bits and phases.
- `hermitianPauli` : the tensor product of Pauli matrices with given bits and sign.
- `exists_hasEnergyTransfer_hermitianPauli` : the selection rule for stabilizers given by
  their bits and signs, whose only hypothesis is the orthogonality of the bits.

## iii. Table of contents

- A. The sign of a bit
- B. Pauli strings
- C. The symplectic form
- D. The selection rule
- E. Tensor products of Pauli matrices

## iv. References

- D. Gottesman, Stabilizer codes and quantum error correction, PhD thesis, Caltech (1997).
- A. R. Calderbank, E. M. Rains, P. W. Shor and N. J. A. Sloane, Phys. Rev. Lett. 78, 405
  (1997).

-/

namespace WeylLib.SchriefferWolff

open Finset Matrix

variable {𝕜 : Type*} [Field 𝕜] {ι : Type*} [Fintype ι] [DecidableEq ι]

/-!

## A. The sign of a bit

-/

/-- The sign `(-1) ^ a` of a bit `a`. -/
def bitSign (𝕜 : Type*) [Field 𝕜] (a : ZMod 2) : 𝕜 := if a = 0 then 1 else -1

lemma zmod_two_eq_zero_or_one (a : ZMod 2) : a = 0 ∨ a = 1 := by
  revert a
  decide

@[simp]
lemma bitSign_zero : bitSign 𝕜 0 = 1 := by
  simp [bitSign]

lemma bitSign_of_ne_zero {a : ZMod 2} (h : a ≠ 0) : bitSign 𝕜 a = -1 := by
  simp [bitSign, h]

lemma bitSign_add (a b : ZMod 2) : bitSign 𝕜 (a + b) = bitSign 𝕜 a * bitSign 𝕜 b := by
  have h : (1 : ZMod 2) + 1 = 0 := by decide
  rcases zmod_two_eq_zero_or_one a with rfl | rfl <;>
    rcases zmod_two_eq_zero_or_one b with rfl | rfl <;> simp [bitSign, h]

lemma bitSign_mul_self (a : ZMod 2) : bitSign 𝕜 a * bitSign 𝕜 a = 1 := by
  rw [← bitSign_add, CharTwo.add_self_eq_zero, bitSign_zero]

/-!

## B. Pauli strings

-/

/-- The Pauli string `X ^ x * Z ^ z` with bits `v = (x, z)`, as a matrix on the
computational basis: it sends the basis state `b` to `(-1) ^ (z ⬝ᵥ b)` times the basis
state `b + x`. -/
def pauliString (𝕜 : Type*) [Field 𝕜] (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    Matrix (ι → ZMod 2) (ι → ZMod 2) 𝕜 :=
  Matrix.of fun a b => if a = b + v.1 then bitSign 𝕜 (v.2 ⬝ᵥ b) else 0

omit [DecidableEq ι] in
lemma pauliString_zero : pauliString 𝕜 (0 : (ι → ZMod 2) × (ι → ZMod 2)) = 1 := by
  ext a b
  simp [pauliString, Matrix.one_apply]

/-- The product of two Pauli strings is the Pauli string of the sum of their bits, up to
the sign picked up by moving `Z ^ z` through `X ^ x'`. -/
lemma pauliString_mul (v w : (ι → ZMod 2) × (ι → ZMod 2)) :
    pauliString 𝕜 v * pauliString 𝕜 w = bitSign 𝕜 (v.2 ⬝ᵥ w.1) • pauliString 𝕜 (v + w) := by
  ext a c
  simp only [Matrix.mul_apply, pauliString, Matrix.of_apply, Matrix.smul_apply, smul_eq_mul,
    Prod.fst_add, Prod.snd_add]
  rw [Finset.sum_eq_single (c + w.1)]
  · have e : c + w.1 + v.1 = c + (v.1 + w.1) := by abel
    rw [e]
    by_cases h : a = c + (v.1 + w.1)
    · simp only [h, ↓reduceIte]
      rw [dotProduct_add, add_dotProduct, bitSign_add, bitSign_add]
      ring
    · simp [h]
  · intro b _ hb
    simp [hb]
  · intro h
    exact absurd (mem_univ _) h

lemma pauliString_mul_self (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    pauliString 𝕜 v * pauliString 𝕜 v = bitSign 𝕜 (v.2 ⬝ᵥ v.1) • 1 := by
  have hv : v + v = 0 :=
    Prod.ext (funext fun i => CharTwo.add_self_eq_zero _)
      (funext fun i => CharTwo.add_self_eq_zero _)
  rw [pauliString_mul, hv, pauliString_zero]

/-- A Pauli string times a phase `c` with `c * c = (-1) ^ (z ⬝ᵥ x)` is an involution. -/
lemma smul_pauliString_mul_self {v : (ι → ZMod 2) × (ι → ZMod 2)} {c : 𝕜}
    (h : c * c = bitSign 𝕜 (v.2 ⬝ᵥ v.1)) :
    (c • pauliString 𝕜 v) * (c • pauliString 𝕜 v) = 1 := by
  rw [smul_mul_smul_comm, pauliString_mul_self, smul_smul, h, bitSign_mul_self, one_smul]

/-!

## C. The symplectic form

-/

/-- The symplectic form on the bits of Pauli strings: it vanishes exactly when the two
strings commute. -/
def symplectic (v w : (ι → ZMod 2) × (ι → ZMod 2)) : ZMod 2 := v.2 ⬝ᵥ w.1 + w.2 ⬝ᵥ v.1

lemma pauliString_mul_comm (v w : (ι → ZMod 2) × (ι → ZMod 2)) :
    pauliString 𝕜 v * pauliString 𝕜 w
      = bitSign 𝕜 (symplectic v w) • (pauliString 𝕜 w * pauliString 𝕜 v) := by
  rw [pauliString_mul, pauliString_mul, smul_smul, symplectic, bitSign_add, mul_assoc,
    bitSign_mul_self, mul_one, add_comm w v]

/-- Pauli strings commute when the symplectic form of their bits vanishes and anticommute
otherwise. -/
theorem commutesUpToSign_pauliString :
    CommutesUpToSign (pauliString 𝕜 (ι := ι)) symplectic := by
  intro v w
  constructor
  · intro h
    rw [Commute, SemiconjBy, pauliString_mul_comm, h, bitSign_zero, one_smul]
  · intro h
    rw [pauliString_mul_comm, bitSign_of_ne_zero h, neg_one_smul]

/-- Phases do not change whether two operators commute or anticommute. -/
lemma CommutesUpToSign.smul {A : Type*} [Ring A] [Algebra 𝕜 A] {V : Type*} {W : V → A}
    {ω : V → V → ZMod 2} (hW : CommutesUpToSign W ω) (c : V → 𝕜) :
    CommutesUpToSign (fun v => c v • W v) ω := by
  intro v w
  constructor
  · intro h
    exact (((hW v w).1 h).smul_left (c v)).smul_right (c w)
  · intro h
    simp only [smul_mul_smul_comm]
    rw [(hW v w).2 h, mul_comm (c w) (c v), smul_neg]

/-!

## D. The selection rule

-/

/-- The selection rule of a stabilizer Hamiltonian in terms of bits: with stabilizers
`c (s i) • pauliString (s i)` that are involutions and pairwise orthogonal under the
symplectic form, the string `c p • pauliString p` is a sum of terms `T b`, where `b` runs
over the sets of stabilizers that are not orthogonal to `p`, and `T b` changes the weighted
number of violated stabilizers by the weight of those stabilizers minus twice the weight
of `b`. The phases `c` make the strings Hermitian, as for the Pauli matrix `Y`. -/
theorem exists_hasEnergyTransfer_pauliString {κ : Type*} [DecidableEq κ]
    (h2 : (2 : 𝕜) ≠ 0) (c : (ι → ZMod 2) × (ι → ZMod 2) → 𝕜)
    {s : κ → (ι → ZMod 2) × (ι → ZMod 2)} (w : κ → 𝕜) {t : Finset κ}
    (hS : ∀ i ∈ t, c (s i) * c (s i) = bitSign 𝕜 ((s i).2 ⬝ᵥ (s i).1))
    (hω : ∀ i ∈ t, ∀ j ∈ t, symplectic (s i) (s j) = 0)
    (p : (ι → ZMod 2) × (ι → ZMod 2)) :
    ∃ T : Finset κ → Matrix (ι → ZMod 2) (ι → ZMod 2) 𝕜,
      ∑ b ∈ (t.filter fun i => symplectic p (s i) ≠ 0).powerset, T b
        = c p • pauliString 𝕜 p ∧
      ∀ b ⊆ t.filter fun i => symplectic p (s i) ≠ 0, HasEnergyTransfer
        (violations 𝕜 (fun i => c (s i) • pauliString 𝕜 (s i)) w t)
        (∑ i ∈ t.filter fun i => symplectic p (s i) ≠ 0, w i - 2 * ∑ i ∈ b, w i) (T b) :=
  exists_hasEnergyTransfer_of_commutesUpToSign h2 (commutesUpToSign_pauliString.smul c) w
    (fun i hi => smul_pauliString_mul_self (hS i hi)) hω p

/-!

## E. Tensor products of Pauli matrices

-/

lemma bitSign_natCast (n : ℕ) : bitSign 𝕜 (n : ZMod 2) = (-1) ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ, bitSign_add, ih, pow_succ,
      bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide)]

/-- The number of qubits on which a Pauli string has both bits set, that is, on which it
is the Pauli matrix `Y` up to a phase. -/
def yCount (v : (ι → ZMod 2) × (ι → ZMod 2)) : ℕ :=
  (univ.filter fun j => v.2 j ≠ 0 ∧ v.1 j ≠ 0).card

omit [DecidableEq ι] in
lemma natCast_yCount (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    (yCount v : ZMod 2) = v.2 ⬝ᵥ v.1 := by
  rw [yCount, card_filter, Nat.cast_sum, dotProduct]
  refine sum_congr rfl fun j _ => ?_
  rcases zmod_two_eq_zero_or_one (v.2 j) with h | h <;>
    rcases zmod_two_eq_zero_or_one (v.1 j) with h' | h' <;> simp [h, h']

/-- The tensor product of Pauli matrices with bits `v` and sign `(-1) ^ σ`: the Pauli
string `X ^ x * Z ^ z` times one factor `i` for every qubit that carries `Y = i X Z`, where
`i` is a square root of `-1`. -/
def hermitianPauli (i : 𝕜) (σ : ZMod 2) (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    Matrix (ι → ZMod 2) (ι → ZMod 2) 𝕜 :=
  (bitSign 𝕜 σ * i ^ yCount v) • pauliString 𝕜 v

/-- A tensor product of Pauli matrices is an involution. -/
lemma hermitianPauli_mul_self {i : 𝕜} (hi : i * i = -1) (σ : ZMod 2)
    (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    hermitianPauli i σ v * hermitianPauli i σ v = 1 := by
  refine smul_pauliString_mul_self ?_
  rw [mul_mul_mul_comm, bitSign_mul_self, one_mul, ← mul_pow, hi, ← bitSign_natCast,
    natCast_yCount]

/-- Relabelling the operators does not change whether they commute or anticommute. -/
lemma CommutesUpToSign.comp {A : Type*} [Ring A] {V V' : Type*} {W : V → A}
    {ω : V → V → ZMod 2} (hW : CommutesUpToSign W ω) (f : V' → V) :
    CommutesUpToSign (fun a => W (f a)) (fun a b => ω (f a) (f b)) :=
  fun a b => hW (f a) (f b)

/-- The selection rule of a stabilizer Hamiltonian whose stabilizers are tensor products of
Pauli matrices with bits `s k` and signs `(-1) ^ σ k`: when the bits are pairwise
orthogonal under the symplectic form, the Pauli string with bits `p` is a sum of terms
`T b`, where `b` runs over the sets of stabilizers that are not orthogonal to `p`, and
`T b` changes the weighted number of violated stabilizers by the weight of those
stabilizers minus twice the weight of `b`. Every hypothesis is a statement about bits. -/
theorem exists_hasEnergyTransfer_hermitianPauli {κ : Type*} [DecidableEq κ]
    (h2 : (2 : 𝕜) ≠ 0) {i : 𝕜} (hi : i * i = -1) (σ : κ → ZMod 2)
    {s : κ → (ι → ZMod 2) × (ι → ZMod 2)} (w : κ → 𝕜) {t : Finset κ}
    (hω : ∀ k ∈ t, ∀ l ∈ t, symplectic (s k) (s l) = 0)
    (p : (ι → ZMod 2) × (ι → ZMod 2)) :
    ∃ T : Finset κ → Matrix (ι → ZMod 2) (ι → ZMod 2) 𝕜,
      ∑ b ∈ (t.filter fun k => symplectic p (s k) ≠ 0).powerset, T b = pauliString 𝕜 p ∧
      ∀ b ⊆ t.filter fun k => symplectic p (s k) ≠ 0, HasEnergyTransfer
        (violations 𝕜 (fun k => hermitianPauli i (σ k) (s k)) w t)
        (∑ k ∈ t.filter fun k => symplectic p (s k) ≠ 0, w k - 2 * ∑ k ∈ b, w k) (T b) := by
  have hW := ((commutesUpToSign_pauliString (𝕜 := 𝕜) (ι := ι)).comp
    (fun o : Option κ => o.elim p s)).smul
    (fun o : Option κ => o.elim 1 fun k => bitSign 𝕜 (σ k) * i ^ yCount (s k))
  have h := exists_hasEnergyTransfer_of_commutesUpToSign h2 hW (s := some) w (t := t)
    (fun k _ => hermitianPauli_mul_self hi (σ k) (s k)) hω none
  simp only [Option.elim_none, Option.elim_some, one_smul] at h
  exact h

end WeylLib.SchriefferWolff
