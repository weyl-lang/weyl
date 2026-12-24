import WeylLib.SchriefferWolff.Unitary
import Mathlib.RingTheory.PowerSeries.Exp
import Mathlib.RingTheory.PowerSeries.Trunc
import Mathlib.Algebra.Polynomial.AlgebraMap
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Tactic.NoncommRing
/-!

# The Schrieffer–Wolff generator

## i. Overview

A perturbed Hamiltonian `H = H₀ + ε H₁ + ⋯` has many block diagonalizations. The
Schrieffer–Wolff transformation is the one written as `e^S` with a generator
`S = ε S₁ + ε² S₂ + ⋯` all of whose coefficients are off-diagonal. This file shows that
such a generator exists and is unique: there is exactly one off-diagonal series `S`
without a constant term for which every coefficient of `e^S * H * e^{-S}` conserves the
unperturbed energy. When `H` is Hermitian the generator is anti-Hermitian, so `e^S` is
unitary.

The exponential of a series without a constant term is defined coefficient by
coefficient, since only finitely many powers contribute to each order. The generator is
found one order at a time: adding a term `s` of order `n + 1` to a generator changes
`e^S * H * e^{-S}` at order `n + 1` by `s * H₀ - H₀ * s` and leaves the lower orders
untouched, so `s` is fixed by the homological equation.

## ii. Key results

- `VanishesBelow` : a series has no terms below a given order.
- `expSeries` : the exponential of a formal power series without a constant term.
- `expSeries_mul_neg` : `e^S * e^{-S} = 1`.
- `exists_generator` : an off-diagonal generator exists.
- `generator_unique` : the off-diagonal generator is unique.
- `adjoint_generator` : the generator of a Hermitian Hamiltonian is anti-Hermitian.
- `expSeries_mul_adjoint` : the exponential of an anti-Hermitian series is unitary.

## iii. Table of contents

- A. Series vanishing below an order
- B. The exponential of a series without a constant term
- C. The inverse of the exponential
- D. Adding a term to the generator
- E. Existence of the generator
- F. Uniqueness of the generator
- G. The generator of a Hermitian Hamiltonian

## iv. References

- J. R. Schrieffer and P. A. Wolff, Phys. Rev. 149, 491 (1966).
- S. Bravyi, D. P. DiVincenzo and D. Loss, Ann. Phys. 326, 2793 (2011).

-/

namespace WeylLib.SchriefferWolff

open PowerSeries Finset

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]

/-!

## A. Series vanishing below an order

-/

/-- The series `F` has no terms of order below `m`. -/
def VanishesBelow (m : ℕ) (F : A⟦X⟧) : Prop := ∀ i < m, coeff i F = 0

lemma VanishesBelow.mono {m m' : ℕ} {F : A⟦X⟧} (h : VanishesBelow m' F) (hm : m ≤ m') :
    VanishesBelow m F := fun i hi => h i (lt_of_lt_of_le hi hm)

lemma vanishesBelow_zero_left (F : A⟦X⟧) : VanishesBelow 0 F :=
  fun i hi => absurd hi (Nat.not_lt_zero i)

lemma vanishesBelow_zero (m : ℕ) : VanishesBelow m (0 : A⟦X⟧) := fun _ _ => map_zero _

lemma VanishesBelow.add {m : ℕ} {F G : A⟦X⟧} (hF : VanishesBelow m F)
    (hG : VanishesBelow m G) : VanishesBelow m (F + G) := fun i hi => by
  rw [map_add, hF i hi, hG i hi, add_zero]

lemma VanishesBelow.neg {m : ℕ} {F : A⟦X⟧} (hF : VanishesBelow m F) :
    VanishesBelow m (-F) := fun i hi => by rw [map_neg, hF i hi, neg_zero]

lemma VanishesBelow.neg_sub_neg {m : ℕ} {F G : A⟦X⟧} (h : VanishesBelow m (F - G)) :
    VanishesBelow m (-F - -G) := by
  rw [← neg_sub']
  exact h.neg

lemma VanishesBelow.smul {m : ℕ} {F : A⟦X⟧} (hF : VanishesBelow m F) (c : 𝕜) :
    VanishesBelow m (c • F) := fun i hi => by rw [coeff_smul, hF i hi, smul_zero]

lemma VanishesBelow.sum {ι : Type*} {m : ℕ} (s : Finset ι) (f : ι → A⟦X⟧)
    (h : ∀ k ∈ s, VanishesBelow m (f k)) : VanishesBelow m (∑ k ∈ s, f k) := fun i hi => by
  rw [map_sum]
  exact sum_eq_zero fun k hk => h k hk i hi

/-- The orders below which two series vanish add under the product. -/
lemma VanishesBelow.mul {a b : ℕ} {F G : A⟦X⟧} (hF : VanishesBelow a F)
    (hG : VanishesBelow b G) : VanishesBelow (a + b) (F * G) := fun i hi => by
  rw [coeff_mul]
  refine sum_eq_zero fun p hp => ?_
  have hp' := mem_antidiagonal.mp hp
  by_cases h : p.1 < a
  · rw [hF _ h, zero_mul]
  · rw [hG _ (by omega), mul_zero]

lemma VanishesBelow.mul_right {m : ℕ} {F : A⟦X⟧} (hF : VanishesBelow m F) (G : A⟦X⟧) :
    VanishesBelow m (F * G) := hF.mul (vanishesBelow_zero_left G)

lemma VanishesBelow.mul_left {m : ℕ} {G : A⟦X⟧} (F : A⟦X⟧) (hG : VanishesBelow m G) :
    VanishesBelow m (F * G) :=
  ((vanishesBelow_zero_left F).mul hG).mono (by omega)

/-- The lowest coefficient of a product whose left factor starts at order `m`. -/
lemma coeff_mul_of_vanishesBelow_left {m : ℕ} {F : A⟦X⟧} (hF : VanishesBelow m F)
    (G : A⟦X⟧) : coeff m (F * G) = coeff m F * constantCoeff G := by
  rw [coeff_mul, sum_eq_single (m, 0)]
  · rw [coeff_zero_eq_constantCoeff_apply]
  · intro p hp hne
    have hp' := mem_antidiagonal.mp hp
    have h : p.1 < m := by
      by_contra hlt
      exact hne (Prod.ext (by show p.1 = m; omega) (by show p.2 = 0; omega))
    rw [hF _ h, zero_mul]
  · intro h
    exact absurd (mem_antidiagonal.mpr (add_zero m)) h

/-- The lowest coefficient of a product whose right factor starts at order `m`. -/
lemma coeff_mul_of_vanishesBelow_right {m : ℕ} {G : A⟦X⟧} (F : A⟦X⟧)
    (hG : VanishesBelow m G) : coeff m (F * G) = constantCoeff F * coeff m G := by
  rw [coeff_mul, sum_eq_single (0, m)]
  · rw [coeff_zero_eq_constantCoeff_apply]
  · intro p hp hne
    have hp' := mem_antidiagonal.mp hp
    have h : p.2 < m := by
      by_contra hlt
      exact hne (Prod.ext (by show p.1 = 0; omega) (by show p.2 = m; omega))
    rw [hG _ h, mul_zero]
  · intro h
    exact absurd (mem_antidiagonal.mpr (zero_add m)) h

/-- The `k`-th power of a series without a constant term starts at order `k`. -/
lemma vanishesBelow_pow {S : A⟦X⟧} (hS : constantCoeff S = 0) (k : ℕ) :
    VanishesBelow k (S ^ k) := by
  have h1 : VanishesBelow 1 S := fun i hi => by
    obtain rfl : i = 0 := by omega
    rw [coeff_zero_eq_constantCoeff_apply, hS]
  induction k with
  | zero => exact vanishesBelow_zero_left _
  | succ k ih =>
    rw [pow_succ]
    exact ih.mul h1

/-- Powers of two series that agree below order `m` agree below order `m`. -/
lemma pow_sub_pow_vanishesBelow {m : ℕ} {S S' : A⟦X⟧} (h : VanishesBelow m (S - S'))
    (k : ℕ) : VanishesBelow m (S ^ k - S' ^ k) := by
  induction k with
  | zero =>
    rw [pow_zero, pow_zero, sub_self]
    exact vanishesBelow_zero m
  | succ k ih =>
    have e : S ^ (k + 1) - S' ^ (k + 1) = (S ^ k - S' ^ k) * S + S' ^ k * (S - S') := by
      rw [pow_succ, pow_succ]
      noncomm_ring
    rw [e]
    exact (ih.mul_right S).add (h.mul_left _)

/-- Adding a term of order `n + 1` to a series without a constant term changes its
powers from the second on only at orders above `n + 1`. -/
lemma add_pow_sub_pow_vanishesBelow {n : ℕ} {S T : A⟦X⟧} (hS : constantCoeff S = 0)
    (hT : VanishesBelow (n + 1) T) (k : ℕ) :
    VanishesBelow (n + 2) ((S + T) ^ (k + 1 + 1) - S ^ (k + 1 + 1)) := by
  have h1 : VanishesBelow 1 (S + T) := by
    have hS1 := vanishesBelow_pow hS 1
    rw [pow_one] at hS1
    exact hS1.add (hT.mono (by omega))
  have hD : VanishesBelow (n + 1) ((S + T) ^ (k + 1) - S ^ (k + 1)) :=
    pow_sub_pow_vanishesBelow (by rwa [add_sub_cancel_left]) (k + 1)
  have e : (S + T) ^ (k + 1 + 1) - S ^ (k + 1 + 1) =
      ((S + T) ^ (k + 1) - S ^ (k + 1)) * (S + T) + S ^ (k + 1) * T := by
    rw [pow_succ (S + T) (k + 1), pow_succ S (k + 1)]
    noncomm_ring
  rw [e]
  exact (hD.mul h1).add (((vanishesBelow_pow hS (k + 1)).mul hT).mono (by omega))

/-!

## B. The exponential of a series without a constant term

-/

/-- The exponential `∑ₖ Sᵏ / k!` of a formal power series `S` without a constant term.
The coefficient of order `n` only involves the powers up to the `n`-th. The definition is
total: it is the exponential when `S` has no constant term and `𝕜` has characteristic
zero, which the lemmas about it assume, and a junk value otherwise. -/
noncomputable def expSeries (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]
    (S : A⟦X⟧) : A⟦X⟧ :=
  mk fun n => coeff n (∑ k ∈ range (n + 1), (Nat.factorial k : 𝕜)⁻¹ • S ^ k)

/-- The coefficient of order `n` of the exponential, from any partial sum that reaches
the `n`-th power. -/
lemma coeff_expSeries_of_le {S : A⟦X⟧} (hS : constantCoeff S = 0) {n N : ℕ} (h : n ≤ N) :
    coeff n (expSeries 𝕜 S) =
      coeff n (∑ k ∈ range (N + 1), (Nat.factorial k : 𝕜)⁻¹ • S ^ k) := by
  rw [expSeries, coeff_mk, map_sum, map_sum]
  refine sum_subset (range_mono (by omega)) fun k _ hk => ?_
  rw [coeff_smul, vanishesBelow_pow hS k n (by have := mem_range.not.mp hk; omega), smul_zero]

lemma vanishesBelow_expSeries_sub_sum {S : A⟦X⟧} (hS : constantCoeff S = 0) (N : ℕ) :
    VanishesBelow (N + 1)
      (expSeries 𝕜 S - ∑ k ∈ range (N + 1), (Nat.factorial k : 𝕜)⁻¹ • S ^ k) := fun i hi => by
  rw [map_sub, coeff_expSeries_of_le hS (by omega : i ≤ N), sub_self]

@[simp]
lemma constantCoeff_expSeries (S : A⟦X⟧) : constantCoeff (expSeries 𝕜 S) = 1 := by
  rw [← coeff_zero_eq_constantCoeff_apply, expSeries, coeff_mk]
  simp

/-- The exponentials of two series that agree below order `m` agree below order `m`. -/
lemma expSeries_sub_vanishesBelow {m : ℕ} {S S' : A⟦X⟧} (hS : constantCoeff S = 0)
    (hS' : constantCoeff S' = 0) (h : VanishesBelow m (S - S')) :
    VanishesBelow m (expSeries 𝕜 S - expSeries 𝕜 S') := fun i hi => by
  rw [map_sub, coeff_expSeries_of_le hS le_rfl, coeff_expSeries_of_le hS' le_rfl, ← map_sub,
    ← sum_sub_distrib]
  refine VanishesBelow.sum _ _ (fun k _ => ?_) i hi
  rw [← smul_sub]
  exact (pow_sub_pow_vanishesBelow h k).smul _

/-- Adding a term `T` of order `n + 1` to a series without a constant term adds `T` to
its exponential, up to terms of order above `n + 1`. -/
lemma expSeries_add_vanishesBelow {n : ℕ} {S T : A⟦X⟧} (hS : constantCoeff S = 0)
    (hT : VanishesBelow (n + 1) T) :
    VanishesBelow (n + 2) (expSeries 𝕜 (S + T) - expSeries 𝕜 S - T) := by
  have hST : constantCoeff (S + T) = 0 := by
    rw [map_add, hS, ← coeff_zero_eq_constantCoeff_apply, hT 0 (by omega), add_zero]
  have key : ∑ k ∈ range (n + 1 + 1), (Nat.factorial k : 𝕜)⁻¹ • (S + T) ^ k -
      ∑ k ∈ range (n + 1 + 1), (Nat.factorial k : 𝕜)⁻¹ • S ^ k - T =
      ∑ k ∈ range n, (Nat.factorial (k + 1 + 1) : 𝕜)⁻¹ •
        ((S + T) ^ (k + 1 + 1) - S ^ (k + 1 + 1)) := by
    rw [← sum_sub_distrib, sum_range_succ', sum_range_succ']
    simp [smul_sub]
  intro i hi
  rw [map_sub, map_sub, coeff_expSeries_of_le hST (by omega : i ≤ n + 1),
    coeff_expSeries_of_le hS (by omega : i ≤ n + 1), ← map_sub, ← map_sub, key]
  exact VanishesBelow.sum _ _
    (fun k _ => (add_pow_sub_pow_vanishesBelow hS hT k).smul _) i hi

/-- The change of the exponential when a term `T` of order `n + 1` is added: nothing
below order `n + 1`, and `T` at order `n + 1`. -/
lemma expSeries_add_sub {n : ℕ} {S T : A⟦X⟧} (hS : constantCoeff S = 0)
    (hT : VanishesBelow (n + 1) T) :
    VanishesBelow (n + 1) (expSeries 𝕜 (S + T) - expSeries 𝕜 S) ∧
      coeff (n + 1) (expSeries 𝕜 (S + T) - expSeries 𝕜 S) = coeff (n + 1) T := by
  have h := expSeries_add_vanishesBelow (𝕜 := 𝕜) hS hT
  refine ⟨?_, ?_⟩
  · have e : expSeries 𝕜 (S + T) - expSeries 𝕜 S =
        expSeries 𝕜 (S + T) - expSeries 𝕜 S - T + T := (sub_add_cancel _ _).symm
    rw [e]
    exact (h.mono (by omega)).add hT
  · have h' := h (n + 1) (by omega)
    rw [map_sub] at h'
    exact sub_eq_zero.mp h'

/-!

## C. The inverse of the exponential

-/

section inverse

variable [CharZero 𝕜]

/-- The partial sum of the exponential series is the truncated scalar exponential
evaluated at the series. -/
lemma aeval_trunc_exp (S : A⟦X⟧) (n : ℕ) :
    Polynomial.aeval S (trunc (n + 1) (PowerSeries.exp 𝕜)) =
      ∑ k ∈ range (n + 1), (Nat.factorial k : 𝕜)⁻¹ • S ^ k := by
  rw [trunc_apply, map_sum, Nat.Ico_zero_eq_range]
  refine sum_congr rfl fun k _ => ?_
  rw [Polynomial.aeval_monomial, coeff_exp, ← Algebra.smul_def]
  simp

/-- The partial sum of the exponential series of `-S` is the truncated scalar exponential
of the negated variable evaluated at `S`. -/
lemma aeval_trunc_exp_neg (S : A⟦X⟧) (n : ℕ) :
    Polynomial.aeval S (trunc (n + 1) (evalNegHom (PowerSeries.exp 𝕜))) =
      ∑ k ∈ range (n + 1), (Nat.factorial k : 𝕜)⁻¹ • (-S) ^ k := by
  rw [trunc_apply, map_sum, Nat.Ico_zero_eq_range]
  refine sum_congr rfl fun k _ => ?_
  rw [Polynomial.aeval_monomial, evalNegHom, coeff_rescale, coeff_exp, ← Algebra.smul_def]
  rcases Nat.even_or_odd k with h | h <;> simp [h.neg_pow]

/-- The product of the partial sums of the exponential series of `S` and of `-S` is `1`
up to the order of the partial sums. -/
lemma aeval_trunc_exp_mul_vanishesBelow {S : A⟦X⟧} (hS : constantCoeff S = 0) (n : ℕ) :
    VanishesBelow (n + 1) (Polynomial.aeval S (trunc (n + 1) (PowerSeries.exp 𝕜)) *
      Polynomial.aeval S (trunc (n + 1) (evalNegHom (PowerSeries.exp 𝕜))) - 1) := by
  set p := trunc (n + 1) (PowerSeries.exp 𝕜)
  set q := trunc (n + 1) (evalNegHom (PowerSeries.exp 𝕜))
  have h1 : trunc (n + 1) ((p * q : Polynomial 𝕜) : 𝕜⟦X⟧) = 1 := by
    rw [Polynomial.coe_mul, trunc_trunc_mul_trunc, exp_mul_exp_neg_eq_one, trunc_one]
  have h2 : Polynomial.X ^ (n + 1) ∣ p * q - 1 := by
    rw [Polynomial.X_pow_dvd_iff]
    intro d hd
    have h := congrArg (fun f : Polynomial 𝕜 => f.coeff d) h1
    simp only [coeff_trunc, hd, ↓reduceIte, Polynomial.coeff_coe] at h
    rw [Polynomial.coeff_sub, h, sub_self]
  obtain ⟨r, hr⟩ := h2
  have h3 : Polynomial.aeval S p * Polynomial.aeval S q - 1 =
      S ^ (n + 1) * Polynomial.aeval S r := by
    have h := congrArg (Polynomial.aeval S) hr
    simpa using h
  rw [h3]
  exact (vanishesBelow_pow hS (n + 1)).mul_right _

/-- The exponential of `-S` is the inverse of the exponential of `S`. -/
theorem expSeries_mul_neg {S : A⟦X⟧} (hS : constantCoeff S = 0) :
    expSeries 𝕜 S * expSeries 𝕜 (-S) = 1 := by
  have hS' : constantCoeff (-S) = 0 := by rw [map_neg, hS, neg_zero]
  ext n
  have hP := vanishesBelow_expSeries_sub_sum (𝕜 := 𝕜) hS n
  have hQ := vanishesBelow_expSeries_sub_sum (𝕜 := 𝕜) hS' n
  rw [← aeval_trunc_exp] at hP
  rw [← aeval_trunc_exp_neg] at hQ
  have hPQ := aeval_trunc_exp_mul_vanishesBelow (𝕜 := 𝕜) hS n
  set P := Polynomial.aeval S (trunc (n + 1) (PowerSeries.exp 𝕜))
  set Q := Polynomial.aeval S (trunc (n + 1) (evalNegHom (PowerSeries.exp 𝕜)))
  have e : expSeries 𝕜 S * expSeries 𝕜 (-S) - 1 = (expSeries 𝕜 S - P) * expSeries 𝕜 (-S) +
      P * (expSeries 𝕜 (-S) - Q) + (P * Q - 1) := by noncomm_ring
  have h := ((hP.mul_right (expSeries 𝕜 (-S))).add (hQ.mul_left P)).add hPQ n (by omega)
  rw [← e, map_sub] at h
  exact sub_eq_zero.mp h

/-- The exponential of `S` is the inverse of the exponential of `-S`. -/
lemma expSeries_neg_mul {S : A⟦X⟧} (hS : constantCoeff S = 0) :
    expSeries 𝕜 (-S) * expSeries 𝕜 S = 1 := by
  have h := expSeries_mul_neg (𝕜 := 𝕜) (S := -S) (by rw [map_neg, hS, neg_zero])
  rwa [neg_neg] at h

end inverse

/-!

## D. Adding a term to the generator

-/

/-- Adding a term `T` of order `n + 1` to a generator `S` leaves the transformed
Hamiltonian unchanged below order `n + 1` and changes it by `T * H₀ - H₀ * T` at order
`n + 1`. -/
lemma conj_add {n : ℕ} {H₀ : A} {H S T : A⟦X⟧} (hH : constantCoeff H = H₀)
    (hS : constantCoeff S = 0) (hT : VanishesBelow (n + 1) T) :
    VanishesBelow (n + 1) (expSeries 𝕜 (S + T) * H * expSeries 𝕜 (-(S + T)) -
      expSeries 𝕜 S * H * expSeries 𝕜 (-S)) ∧
    coeff (n + 1) (expSeries 𝕜 (S + T) * H * expSeries 𝕜 (-(S + T))) =
      coeff (n + 1) (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) +
        (coeff (n + 1) T * H₀ - H₀ * coeff (n + 1) T) := by
  have hS' : constantCoeff (-S) = 0 := by rw [map_neg, hS, neg_zero]
  obtain ⟨hP, hPc⟩ := expSeries_add_sub (𝕜 := 𝕜) hS hT
  obtain ⟨hQ, hQc⟩ := expSeries_add_sub (𝕜 := 𝕜) hS' hT.neg
  rw [← neg_add] at hQ hQc
  have e : expSeries 𝕜 (S + T) * H * expSeries 𝕜 (-(S + T)) -
      expSeries 𝕜 S * H * expSeries 𝕜 (-S) =
      (expSeries 𝕜 (S + T) - expSeries 𝕜 S) * (H * expSeries 𝕜 (-S)) +
      expSeries 𝕜 S * H * (expSeries 𝕜 (-(S + T)) - expSeries 𝕜 (-S)) +
      (expSeries 𝕜 (S + T) - expSeries 𝕜 S) * H *
        (expSeries 𝕜 (-(S + T)) - expSeries 𝕜 (-S)) := by noncomm_ring
  refine ⟨?_, ?_⟩
  · rw [e]
    exact ((hP.mul_right _).add (hQ.mul_left _)).add ((hP.mul_right H).mul_right _)
  · have h3 := ((hP.mul_right H).mul hQ) (n + 1) (by omega)
    have h := congrArg (coeff (n + 1)) e
    rw [map_sub, map_add, map_add, coeff_mul_of_vanishesBelow_left hP,
      coeff_mul_of_vanishesBelow_right _ hQ, hPc, hQc, h3, RingHom.map_mul, RingHom.map_mul, hH,
      constantCoeff_expSeries, constantCoeff_expSeries, mul_one, one_mul, add_zero, map_neg,
      mul_neg, sub_eq_iff_eq_add] at h
    rw [h]
    abel

/-!

## E. Existence of the generator

-/

/-- The generator through order `n` for the perturbed Hamiltonian `H`: each order adds
the off-diagonal solution of the homological equation for the transformed Hamiltonian of
the orders before it. -/
noncomputable def generatorSeq {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧) : ℕ → A⟦X⟧
  | 0 => 0
  | n + 1 => generatorSeq hH₀ H n + monomial (n + 1) (Classical.choose (exists_comm_add_eq hH₀
      (coeff (n + 1) (expSeries 𝕜 (generatorSeq hH₀ H n) * H *
        expSeries 𝕜 (-generatorSeq hH₀ H n))))).1

lemma vanishesBelow_monomial (n : ℕ) (s : A) : VanishesBelow n (monomial n s : A⟦X⟧) :=
  fun i hi => by
    rw [coeff_monomial, ite_eq_right_iff]
    intro h
    omega

lemma constantCoeff_generatorSeq {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧) (n : ℕ) :
    constantCoeff (generatorSeq hH₀ H n) = 0 := by
  induction n with
  | zero => rw [generatorSeq, map_zero]
  | succ n ih =>
    rw [generatorSeq, map_add, ih, zero_add, ← coeff_zero_eq_constantCoeff_apply,
      vanishesBelow_monomial (n + 1) _ 0 (by omega)]

lemma coeff_generatorSeq_mem_offDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (n i : ℕ) : coeff i (generatorSeq hH₀ H n) ∈ offDiagonal 𝕜 H₀ := by
  induction n with
  | zero =>
    rw [generatorSeq, map_zero]
    exact Submodule.zero_mem _
  | succ n ih =>
    rw [generatorSeq, map_add, coeff_monomial]
    refine Submodule.add_mem _ ih ?_
    split_ifs
    · exact (Classical.choose_spec (exists_comm_add_eq hH₀ _)).1
    · exact Submodule.zero_mem _

/-- The orders of the generator already fixed do not change afterwards. -/
lemma coeff_generatorSeq_of_le {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧) {i n : ℕ}
    (h : i ≤ n) : coeff i (generatorSeq hH₀ H n) = coeff i (generatorSeq hH₀ H i) := by
  induction n, h using Nat.le_induction with
  | base => rfl
  | succ n hn ih =>
    rw [generatorSeq, map_add, ih, vanishesBelow_monomial (n + 1) _ i (by omega), add_zero]

/-- The Hamiltonian transformed by the generator through order `n` is block-diagonal
through order `n`. -/
lemma coeff_conj_generatorSeq_mem_blockDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {H : A⟦X⟧}
    (hH : constantCoeff H = H₀) (n : ℕ) : ∀ i ≤ n,
    coeff i (expSeries 𝕜 (generatorSeq hH₀ H n) * H * expSeries 𝕜 (-generatorSeq hH₀ H n)) ∈
      blockDiagonal 𝕜 H₀ := by
  induction n with
  | zero =>
    intro i hi
    obtain rfl : i = 0 := by omega
    rw [coeff_zero_eq_constantCoeff_apply, map_mul, map_mul, constantCoeff_expSeries,
      constantCoeff_expSeries, hH, one_mul, mul_one]
    exact self_mem_blockDiagonal H₀
  | succ n ih =>
    intro i hi
    have hspec := Classical.choose_spec (exists_comm_add_eq hH₀
      (coeff (n + 1) (expSeries 𝕜 (generatorSeq hH₀ H n) * H *
        expSeries 𝕜 (-generatorSeq hH₀ H n))))
    obtain ⟨h1, h2⟩ := conj_add (𝕜 := 𝕜) hH (constantCoeff_generatorSeq hH₀ H n)
      (vanishesBelow_monomial (n + 1) (Classical.choose (exists_comm_add_eq hH₀
        (coeff (n + 1) (expSeries 𝕜 (generatorSeq hH₀ H n) * H *
          expSeries 𝕜 (-generatorSeq hH₀ H n))))).1)
    rw [generatorSeq]
    rcases Nat.lt_or_ge i (n + 1) with hlt | hge
    · have h := h1 i hlt
      rw [map_sub, sub_eq_zero] at h
      rw [h]
      exact ih i (by omega)
    · obtain rfl : i = n + 1 := by omega
      rw [h2, coeff_monomial_same]
      nth_rewrite 1 [← hspec.2.2]
      rw [comm_apply]
      have e : ∀ a b c : A, a - b + c + (b - a) = c := fun a b c => by abel
      rw [e]
      exact hspec.2.1

/-- The Schrieffer–Wolff generator exists: a perturbed Hamiltonian `H` whose unperturbed
part `H₀` splits the algebra has an off-diagonal generator `S` without a constant term
for which every coefficient of `e^S * H * e^{-S}` conserves the unperturbed energy. -/
theorem exists_generator {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) (H : A⟦X⟧)
    (hH : constantCoeff H = H₀) :
    ∃ S : A⟦X⟧, constantCoeff S = 0 ∧ (∀ n, coeff n S ∈ offDiagonal 𝕜 H₀) ∧
      ∀ n, coeff n (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) ∈ blockDiagonal 𝕜 H₀ := by
  set S : A⟦X⟧ := mk fun n => coeff n (generatorSeq hH₀ H n) with hSdef
  have hS0 : constantCoeff S = 0 := by
    rw [← coeff_zero_eq_constantCoeff_apply, hSdef, coeff_mk,
      coeff_zero_eq_constantCoeff_apply, constantCoeff_generatorSeq]
  refine ⟨S, hS0, fun n => ?_, fun n => ?_⟩
  · rw [hSdef, coeff_mk]
    exact coeff_generatorSeq_mem_offDiagonal hH₀ H n n
  · have hG0 := constantCoeff_generatorSeq hH₀ H n
    have hSG : VanishesBelow (n + 1) (S - generatorSeq hH₀ H n) := fun i hi => by
      rw [map_sub, hSdef, coeff_mk, coeff_generatorSeq_of_le hH₀ H (by omega : i ≤ n),
        sub_self]
    have hP := expSeries_sub_vanishesBelow (𝕜 := 𝕜) hS0 hG0 hSG
    have hQ := expSeries_sub_vanishesBelow (𝕜 := 𝕜) (by rw [map_neg, hS0, neg_zero])
      (by rw [map_neg, hG0, neg_zero]) hSG.neg_sub_neg
    have e : expSeries 𝕜 S * H * expSeries 𝕜 (-S) - expSeries 𝕜 (generatorSeq hH₀ H n) * H *
        expSeries 𝕜 (-generatorSeq hH₀ H n) =
        (expSeries 𝕜 S - expSeries 𝕜 (generatorSeq hH₀ H n)) * (H * expSeries 𝕜 (-S)) +
        expSeries 𝕜 (generatorSeq hH₀ H n) * H *
          (expSeries 𝕜 (-S) - expSeries 𝕜 (-generatorSeq hH₀ H n)) := by noncomm_ring
    have h := ((hP.mul_right (H * expSeries 𝕜 (-S))).add
      (hQ.mul_left (expSeries 𝕜 (generatorSeq hH₀ H n) * H))) n (by omega)
    rw [← e, map_sub, sub_eq_zero] at h
    rw [h]
    exact coeff_conj_generatorSeq_mem_blockDiagonal hH₀ hH n n le_rfl

/-!

## F. Uniqueness of the generator

-/

lemma constantCoeff_conj {H₀ : A} {H : A⟦X⟧} (hH : constantCoeff H = H₀) (S : A⟦X⟧) :
    constantCoeff (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) = H₀ := by
  rw [RingHom.map_mul, RingHom.map_mul, constantCoeff_expSeries, constantCoeff_expSeries, hH,
    one_mul, mul_one]

section uniqueness

variable [CharZero 𝕜]

/-- The series `e^{S'} * e^{-S}` intertwines the Hamiltonians transformed by `S` and by
`S'`. -/
lemma expSeries_mul_neg_intertwines {S S' : A⟦X⟧} (hS : constantCoeff S = 0)
    (hS' : constantCoeff S' = 0) (H : A⟦X⟧) :
    expSeries 𝕜 S' * expSeries 𝕜 (-S) * (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) =
      expSeries 𝕜 S' * H * expSeries 𝕜 (-S') * (expSeries 𝕜 S' * expSeries 𝕜 (-S)) := by
  have e₁ : expSeries 𝕜 S' * expSeries 𝕜 (-S) * (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) =
      expSeries 𝕜 S' * (expSeries 𝕜 (-S) * expSeries 𝕜 S) * H * expSeries 𝕜 (-S) := by
    noncomm_ring
  have e₂ : expSeries 𝕜 S' * H * expSeries 𝕜 (-S') * (expSeries 𝕜 S' * expSeries 𝕜 (-S)) =
      expSeries 𝕜 S' * H * (expSeries 𝕜 (-S') * expSeries 𝕜 S') * expSeries 𝕜 (-S) := by
    noncomm_ring
  rw [e₁, e₂, expSeries_neg_mul hS, expSeries_neg_mul hS', mul_one, mul_one]

/-- Two generators of the same Hamiltonian that agree below order `n + 1` differ at order
`n + 1` by a block-diagonal element. -/
lemma coeff_sub_mem_blockDiagonal {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {H S S' : A⟦X⟧}
    (hH : constantCoeff H = H₀) (hS : constantCoeff S = 0)
    (hSb : ∀ n, coeff n (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) ∈ blockDiagonal 𝕜 H₀)
    (hS' : constantCoeff S' = 0)
    (hSb' : ∀ n, coeff n (expSeries 𝕜 S' * H * expSeries 𝕜 (-S')) ∈ blockDiagonal 𝕜 H₀)
    {n : ℕ} (h : VanishesBelow (n + 1) (S' - S)) :
    coeff (n + 1) (S' - S) ∈ blockDiagonal 𝕜 H₀ := by
  obtain ⟨hP, hPc⟩ := expSeries_add_sub (𝕜 := 𝕜) hS h
  rw [add_sub_cancel] at hP hPc
  have e : expSeries 𝕜 S' * expSeries 𝕜 (-S) - 1 =
      (expSeries 𝕜 S' - expSeries 𝕜 S) * expSeries 𝕜 (-S) := by
    rw [sub_mul, expSeries_mul_neg hS]
  have h1 : coeff (n + 1) (1 : A⟦X⟧) = 0 := by
    rw [coeff_one, ite_eq_right_iff]
    intro h0
    omega
  have hc := congrArg (coeff (n + 1)) e
  rw [map_sub, coeff_mul_of_vanishesBelow_left hP, hPc, constantCoeff_expSeries, mul_one, h1,
    sub_zero] at hc
  rw [← hc]
  exact blockDiagonal_of_intertwines hH₀ (constantCoeff_conj hH S) (constantCoeff_conj hH S')
    hSb hSb' (expSeries_mul_neg_intertwines hS hS' H) (n + 1)

/-- The Schrieffer–Wolff generator is unique: two off-diagonal series without a constant
term that both block-diagonalize the perturbed Hamiltonian `H` through their
exponentials are equal. -/
theorem generator_unique {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {H S S' : A⟦X⟧}
    (hH : constantCoeff H = H₀)
    (hS : constantCoeff S = 0) (hSo : ∀ n, coeff n S ∈ offDiagonal 𝕜 H₀)
    (hSb : ∀ n, coeff n (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) ∈ blockDiagonal 𝕜 H₀)
    (hS' : constantCoeff S' = 0) (hSo' : ∀ n, coeff n S' ∈ offDiagonal 𝕜 H₀)
    (hSb' : ∀ n, coeff n (expSeries 𝕜 S' * H * expSeries 𝕜 (-S')) ∈ blockDiagonal 𝕜 H₀) :
    S' = S := by
  have h : ∀ n, VanishesBelow n (S' - S) := by
    intro n
    induction n with
    | zero => exact vanishesBelow_zero_left _
    | succ n ih =>
      intro i hi
      rcases Nat.lt_or_ge i n with hlt | hge
      · exact ih i hlt
      · obtain rfl : i = n := by omega
        cases i with
        | zero => rw [coeff_zero_eq_constantCoeff_apply, map_sub, hS', hS, sub_zero]
        | succ m =>
          refine Submodule.disjoint_def.mp (disjoint_blockDiagonal_offDiagonal (𝕜 := 𝕜) H₀) _
            (coeff_sub_mem_blockDiagonal hH₀ hH hS hSb hS' hSb' ih) ?_
          rw [map_sub]
          exact Submodule.sub_mem _ (hSo' _) (hSo _)
  ext n
  have hn := h (n + 1) n (by omega)
  rw [map_sub] at hn
  exact sub_eq_zero.mp hn

end uniqueness

/-!

## G. The generator of a Hermitian Hamiltonian

-/

section hermitian

variable [StarRing 𝕜] [StarRing A] [StarModule 𝕜 A]

omit [StarRing 𝕜] [StarModule 𝕜 A] in
lemma adjoint_neg (F : A⟦X⟧) : adjoint (-F) = -adjoint F := by
  ext n
  rw [coeff_adjoint, map_neg, map_neg, star_neg, coeff_adjoint]

omit [StarRing 𝕜] [StarModule 𝕜 A] in
lemma adjoint_pow (S : A⟦X⟧) (k : ℕ) : adjoint (S ^ k) = adjoint S ^ k := by
  induction k with
  | zero => rw [pow_zero, pow_zero, adjoint_one]
  | succ k ih => rw [pow_succ, adjoint_mul, ih, pow_succ']

/-- The adjoint of the exponential is the exponential of the adjoint. -/
lemma adjoint_expSeries (S : A⟦X⟧) : adjoint (expSeries 𝕜 S) = expSeries 𝕜 (adjoint S) := by
  ext n
  rw [coeff_adjoint, expSeries, expSeries, coeff_mk, coeff_mk, map_sum, map_sum, star_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [coeff_smul, coeff_smul, star_smul, ← adjoint_pow, coeff_adjoint]
  simp

/-- The adjoint of an element changing the energy of a Hermitian unperturbed Hamiltonian
by `m` changes it by `-star m`. -/
lemma hasEnergyTransfer_star {H₀ X : A} {m : 𝕜} (hH₀ : star H₀ = H₀)
    (hX : HasEnergyTransfer H₀ m X) : HasEnergyTransfer H₀ (-star m) (star X) := by
  have h : comm 𝕜 H₀ X = m • X := hX
  have h' := congrArg star h
  rw [comm_apply, star_sub, star_mul, star_mul, hH₀, star_smul] at h'
  rw [HasEnergyTransfer, comm_apply, neg_smul, ← h', neg_sub]

/-- The adjoint of an off-diagonal element is off-diagonal when the unperturbed
Hamiltonian is Hermitian. -/
lemma star_mem_offDiagonal {H₀ X : A} (hH₀ : star H₀ = H₀) (hX : X ∈ offDiagonal 𝕜 H₀) :
    star X ∈ offDiagonal 𝕜 H₀ := by
  refine Submodule.iSup_induction _ (motive := fun X => star X ∈ offDiagonal 𝕜 H₀) hX
    (fun m x hx => ?_) ?_ fun x y hx hy => ?_
  · refine Submodule.iSup_induction _ (motive := fun X => star X ∈ offDiagonal 𝕜 H₀) hx
      (fun hm y hy => ?_) ?_ fun x y hx hy => ?_
    · exact (hasEnergyTransfer_star hH₀
        ((hasEnergyTransfer_iff_mem_eigenspace H₀ m y).mpr hy)).mem_offDiagonal
        (neg_ne_zero.mpr (star_ne_zero.mpr hm))
    · rw [star_zero]
      exact Submodule.zero_mem _
    · rw [star_add]
      exact Submodule.add_mem _ hx hy
  · rw [star_zero]
    exact Submodule.zero_mem _
  · rw [star_add]
    exact Submodule.add_mem _ hx hy

variable [CharZero 𝕜]

/-- The Schrieffer–Wolff generator of a Hermitian Hamiltonian is anti-Hermitian. -/
theorem adjoint_generator {H₀ : A} (hH₀ : IsSplit 𝕜 H₀) {H S : A⟦X⟧}
    (hH : constantCoeff H = H₀) (hHs : adjoint H = H) (hS : constantCoeff S = 0)
    (hSo : ∀ n, coeff n S ∈ offDiagonal 𝕜 H₀)
    (hSb : ∀ n, coeff n (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) ∈ blockDiagonal 𝕜 H₀) :
    adjoint S = -S := by
  have hH₀s : star H₀ = H₀ := by rw [← hH, ← constantCoeff_adjoint, hHs]
  have e : expSeries 𝕜 (-adjoint S) * H * expSeries 𝕜 (- -adjoint S) =
      adjoint (expSeries 𝕜 S * H * expSeries 𝕜 (-S)) := by
    rw [adjoint_mul, adjoint_mul, adjoint_expSeries, adjoint_expSeries, adjoint_neg, hHs, neg_neg,
      mul_assoc]
  have key : -adjoint S = S := generator_unique hH₀ hH hS hSo hSb
    (by rw [map_neg, constantCoeff_adjoint, hS, star_zero, neg_zero])
    (fun n => by
      rw [map_neg, coeff_adjoint]
      exact Submodule.neg_mem _ (star_mem_offDiagonal hH₀s (hSo n)))
    (fun n => by
      rw [e, coeff_adjoint]
      exact star_mem_blockDiagonal hH₀s (hSb n))
  exact neg_eq_iff_eq_neg.mp key

/-- The exponential of an anti-Hermitian series without a constant term is unitary. -/
theorem expSeries_mul_adjoint {S : A⟦X⟧} (hS : constantCoeff S = 0) (hSa : adjoint S = -S) :
    expSeries 𝕜 S * adjoint (expSeries 𝕜 S) = 1 ∧
      adjoint (expSeries 𝕜 S) * expSeries 𝕜 S = 1 := by
  rw [adjoint_expSeries, hSa]
  exact ⟨expSeries_mul_neg hS, expSeries_neg_mul hS⟩

end hermitian

end WeylLib.SchriefferWolff
