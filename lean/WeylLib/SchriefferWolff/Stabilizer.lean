import WeylLib.SchriefferWolff.Conservation
import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
/-!

# The selection rule of a stabilizer Hamiltonian

## i. Overview

A stabilizer Hamiltonian is built from pairwise commuting involutions `S i`, the
stabilizers. The operator `violations 𝕜 S w t = ∑ i ∈ t, w i • (1 - S i) / 2` adds the
weights `w i` of the stabilizers of `t` that take the value `-1`, and the unperturbed
Hamiltonian `- ∑ i ∈ t, w i • S i` differs from twice this operator by a constant. With
unit weights it counts the violated stabilizers.

An operator `P` that anticommutes with the stabilizers of `u ⊆ t` and commutes with the
other stabilizers of `t` does not change this number by a definite amount: it lowers it on
the stabilizers of `u` that are violated and raises it on those that are not. This file
shows that `P` is a sum of terms indexed by the subsets `b ⊆ u`, the term of `b` changing
the weighted number of violations by `∑ i ∈ u, w i - 2 * ∑ i ∈ b, w i`. The terms are
`P * π b`, where `π b` projects onto the states in which the violated stabilizers of `u`
are exactly those of `b`. With unit weights the change is `#u - 2 * #b`.

This is the hypothesis of `WeylLib.SchriefferWolff.exists_conserving_of_hasEnergyTransfer`.
A perturbation that is a finite sum of such operators therefore has, at every order, an
effective Hamiltonian that conserves the weighted number of violated stabilizers.

## ii. Key results

- `violations` : the weighted number of violated stabilizers.
- `exists_resolution` : the resolution of the identity by the set of violated stabilizers
  among a finite set of commuting involutions.
- `exists_hasEnergyTransfer_of_anticommute` : an operator that commutes or anticommutes
  with every stabilizer is a sum of terms of definite energy transfer.
- `exists_conserving_of_anticommute` : the effective Hamiltonian of a stabilizer
  Hamiltonian perturbed by such operators conserves the weighted number of violated
  stabilizers.
- `CommutesUpToSign` : operators `W v` that commute or anticommute according to a form
  `ω` with values in `ZMod 2`, as Pauli strings do under the symplectic form.
- `exists_hasEnergyTransfer_of_commutesUpToSign` : the selection rule read off from the
  form: `W p` anticommutes with the stabilizers `s i` with `ω p (s i) ≠ 0`.

## iii. Table of contents

- A. The two projections of an involution
- B. The resolution of the identity by the set of violated stabilizers
- C. The selection rule
- D. The effective Hamiltonian
- E. Operators labelled by a symplectic form

## iv. References

- D. Gottesman, Stabilizer codes and quantum error correction, PhD thesis, Caltech (1997).
- J. Vidal, S. Dusuel and K. P. Schmidt, Phys. Rev. B 79, 033109 (2009).

-/

namespace WeylLib.SchriefferWolff

open Finset PowerSeries

variable {𝕜 A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] {ι : Type*}

/-!

## A. The two projections of an involution

-/

lemma half_add_half (h2 : (2 : 𝕜) ≠ 0) (s : A) :
    (2 : 𝕜)⁻¹ • (1 + s) + (2 : 𝕜)⁻¹ • (1 - s) = 1 := by
  have h : (1 + s) + (1 - s) = (2 : 𝕜) • (1 : A) := by
    rw [two_smul]
    abel
  rw [← smul_add, h, smul_smul, inv_mul_cancel₀ h2, one_smul]

lemma mul_half_add {s : A} (hs : s * s = 1) :
    s * ((2 : 𝕜)⁻¹ • (1 + s)) = (1 : 𝕜) • ((2 : 𝕜)⁻¹ • (1 + s)) := by
  rw [one_smul, mul_smul_comm, mul_add, mul_one, hs, add_comm]

lemma mul_half_sub {s : A} (hs : s * s = 1) :
    s * ((2 : 𝕜)⁻¹ • (1 - s)) = (-1 : 𝕜) • ((2 : 𝕜)⁻¹ • (1 - s)) := by
  rw [neg_one_smul, mul_smul_comm, mul_sub, mul_one, hs, ← smul_neg, neg_sub]

lemma half_sub_mul_of_commute {s P : A} (h : Commute P s) :
    (2 : 𝕜)⁻¹ • (1 - s) * P = P * ((2 : 𝕜)⁻¹ • (1 - s)) := by
  rw [smul_mul_assoc, mul_smul_comm, sub_mul, mul_sub, one_mul, mul_one, h.eq]

lemma half_sub_mul_of_anticommute (h2 : (2 : 𝕜) ≠ 0) {s P : A} (h : P * s = -(s * P)) :
    (2 : 𝕜)⁻¹ • (1 - s) * P = P * ((2 : 𝕜)⁻¹ • (1 - s)) + P * s := by
  have hx : s * P = (2 : 𝕜)⁻¹ • (s * P) + (2 : 𝕜)⁻¹ • (s * P) := by
    rw [← add_smul, ← two_mul, mul_inv_cancel₀ h2, one_smul]
  rw [smul_mul_assoc, mul_smul_comm, sub_mul, mul_sub, one_mul, mul_one, h, smul_sub,
    smul_sub, smul_neg]
  generalize s * P = x at hx ⊢
  generalize (2 : 𝕜)⁻¹ • x = b at hx ⊢
  rw [hx]
  abel

/-!

## B. The resolution of the identity by the set of violated stabilizers

-/

/-- The resolution `π` by the set of violated stabilizers, refined by one more involution
`s` with label `a`: the term of `b` is the term of `b` without `a`, restricted to the
states in which `s` is violated when `a ∈ b` and satisfied otherwise. -/
def refine (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] [DecidableEq ι] (s : A)
    (a : ι) (π : Finset ι → A) (b : Finset ι) : A :=
  π (b.erase a) * ((2 : 𝕜)⁻¹ • if a ∈ b then 1 - s else 1 + s)

lemma sum_refine [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0) (s : A) {a : ι} {t : Finset ι}
    (ha : a ∉ t) (π : Finset ι → A) :
    ∑ b ∈ (insert a t).powerset, refine 𝕜 s a π b = ∑ b ∈ t.powerset, π b := by
  calc ∑ b ∈ (insert a t).powerset, refine 𝕜 s a π b
      = ∑ b ∈ t.powerset, (π b * ((2 : 𝕜)⁻¹ • (1 + s)) + π b * ((2 : 𝕜)⁻¹ • (1 - s))) := by
        rw [sum_powerset_insert ha, ← sum_add_distrib]
        refine sum_congr rfl fun b hb => ?_
        have hab : a ∉ b := fun h => ha (mem_powerset.mp hb h)
        simp only [refine, hab, mem_insert_self, ↓reduceIte, erase_insert hab,
          erase_eq_of_notMem hab]
    _ = ∑ b ∈ t.powerset, π b :=
        sum_congr rfl fun b _ => by rw [← mul_add, half_add_half h2, mul_one]

lemma add_mul_mul_eq_smul {s D p e : A} {c d : 𝕜} (hp : Commute s p) (hD : D * p = c • p)
    (he : s * e = d • e) : (s + D) * (p * e) = (c + d) • (p * e) := by
  calc (s + D) * (p * e) = p * (s * e) + D * p * e := by
        rw [add_mul, ← mul_assoc s, hp.eq, mul_assoc p, mul_assoc D]
    _ = (c + d) • (p * e) := by
        rw [he, hD, mul_smul_comm, smul_mul_assoc, ← add_smul, add_comm d c]

lemma mul_refine [DecidableEq ι] {s D : A} (hs : s * s = 1) (x : 𝕜) {π : Finset ι → A}
    {c : 𝕜} {a : ι} {b : Finset ι} (hcomm : Commute s (π (b.erase a)))
    (heig : D * π (b.erase a) = c • π (b.erase a)) :
    (x • s + D) * refine 𝕜 s a π b = (c + if a ∈ b then -x else x) • refine 𝕜 s a π b := by
  by_cases h : a ∈ b
  · simp only [refine, h, ↓reduceIte]
    refine add_mul_mul_eq_smul (hcomm.smul_left x) heig ?_
    rw [smul_mul_assoc, mul_half_sub hs, smul_smul, mul_neg_one]
  · simp only [refine, h, ↓reduceIte]
    refine add_mul_mul_eq_smul (hcomm.smul_left x) heig ?_
    rw [smul_mul_assoc, mul_half_add hs, smul_smul, mul_one]

lemma commute_refine [DecidableEq ι] {s y : A} {π : Finset ι → A} (hs : Commute y s)
    (hπ : ∀ b, Commute y (π b)) (a : ι) (b : Finset ι) : Commute y (refine 𝕜 s a π b) := by
  refine (hπ _).mul_right (Commute.smul_right ?_ _)
  split_ifs
  · exact (Commute.one_right y).sub_right hs
  · exact (Commute.one_right y).add_right hs

/-- A finite set `t` of pairwise commuting involutions resolves the identity into terms
`π b`, `b ⊆ t`, on which the involutions of `b` take the value `-1` and the others the
value `1`, so that a weighted sum of the involutions takes the value
`∑ i ∈ t, w i - 2 * ∑ i ∈ b, w i`. Each term commutes with whatever commutes with the
involutions. -/
lemma exists_resolution [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0) (S : ι → A) (w : ι → 𝕜)
    (t : Finset ι) (hS : ∀ i ∈ t, S i * S i = 1)
    (hc : ∀ i ∈ t, ∀ j ∈ t, Commute (S i) (S j)) :
    ∃ π : Finset ι → A, ∑ b ∈ t.powerset, π b = 1 ∧
      (∀ b ⊆ t, (∑ i ∈ t, w i • S i) * π b
        = (∑ i ∈ t, w i - 2 * ∑ i ∈ b, w i) • π b) ∧
      ∀ y, (∀ i ∈ t, Commute y (S i)) → ∀ b, Commute y (π b) := by
  induction t using Finset.induction_on with
  | empty =>
    refine ⟨fun _ => 1, by simp, fun b hb => ?_, fun y _ _ => Commute.one_right y⟩
    simp [subset_empty.mp hb]
  | insert a t ha ih =>
    obtain ⟨π, hsum, heig, hcomm⟩ := ih (fun i hi => hS i (mem_insert_of_mem hi))
      (fun i hi j hj => hc i (mem_insert_of_mem hi) j (mem_insert_of_mem hj))
    have ha' : ∀ b, Commute (S a) (π b) := hcomm (S a) fun i hi =>
      hc a (mem_insert_self a t) i (mem_insert_of_mem hi)
    refine ⟨refine 𝕜 (S a) a π, ?_, fun b hb => ?_, fun y hy b => ?_⟩
    · rw [sum_refine h2 (S a) ha π, hsum]
    · rw [sum_insert ha, sum_insert ha, mul_refine (hS a (mem_insert_self a t)) (w a)
        (ha' _) (heig _ (subset_insert_iff.mp hb))]
      congr 1
      by_cases h : a ∈ b
      · rw [← add_sum_erase b w h]
        simp only [h, ↓reduceIte]
        ring
      · rw [erase_eq_of_notMem h]
        simp only [h, ↓reduceIte]
        ring
    · exact commute_refine (hy a (mem_insert_self a t))
        (hcomm y fun i hi => hy i (mem_insert_of_mem hi)) a b

/-!

## C. The selection rule

-/

/-- The weighted number of violated stabilizers: the stabilizer `S i`, `i ∈ t`, contributes
`w i` on the states where it takes the value `-1`. -/
def violations (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A] (S : ι → A)
    (w : ι → 𝕜) (t : Finset ι) : A :=
  ∑ i ∈ t, w i • ((2 : 𝕜)⁻¹ • (1 - S i))

lemma commute_violations {S : ι → A} {w : ι → 𝕜} {t : Finset ι} {y : A}
    (h : ∀ i ∈ t, Commute (S i) y) : Commute (violations 𝕜 S w t) y :=
  Commute.sum_left _ _ _ fun i hi =>
    (((Commute.one_left y).sub_left (h i hi)).smul_left _).smul_left _

/-- Moving an operator `P` through the weighted number of violated stabilizers changes it
by the weighted sum of the stabilizers that `P` anticommutes with. -/
lemma violations_mul [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0) {S : ι → A} {w : ι → 𝕜}
    {t u : Finset ι} (hu : u ⊆ t) {P : A} (hanti : ∀ i ∈ u, P * S i = -(S i * P))
    (hcomm : ∀ i ∈ t, i ∉ u → Commute P (S i)) :
    violations 𝕜 S w t * P = P * violations 𝕜 S w t + P * ∑ i ∈ u, w i • S i := by
  have key : ∀ i ∈ t, w i • ((2 : 𝕜)⁻¹ • (1 - S i)) * P
      = P * (w i • ((2 : 𝕜)⁻¹ • (1 - S i))) + if i ∈ u then P * (w i • S i) else 0 := by
    intro i hi
    by_cases hiu : i ∈ u
    · simp only [hiu, ↓reduceIte]
      rw [smul_mul_assoc, half_sub_mul_of_anticommute h2 (hanti i hiu), smul_add,
        mul_smul_comm (w i) P (S i), mul_smul_comm (w i) P]
    · simp only [hiu, ↓reduceIte, add_zero]
      rw [smul_mul_assoc, half_sub_mul_of_commute (hcomm i hi hiu), mul_smul_comm (w i) P]
  rw [violations, sum_mul, sum_congr rfl key, sum_add_distrib, sum_ite_mem,
    inter_eq_right.mpr hu, mul_sum, mul_sum]

/-- **The selection rule of a stabilizer Hamiltonian**: an operator `P` that anticommutes
with the stabilizers of `u` and commutes with the other stabilizers of `t` is a sum of
terms `T b`, `b ⊆ u`, each of which changes the weighted number of violated stabilizers by
`∑ i ∈ u, w i - 2 * ∑ i ∈ b, w i`. -/
theorem exists_hasEnergyTransfer_of_anticommute [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0)
    {S : ι → A} (w : ι → 𝕜) {t u : Finset ι} (hu : u ⊆ t) (hS : ∀ i ∈ t, S i * S i = 1)
    (hc : ∀ i ∈ t, ∀ j ∈ t, Commute (S i) (S j)) {P : A}
    (hanti : ∀ i ∈ u, P * S i = -(S i * P)) (hcomm : ∀ i ∈ t, i ∉ u → Commute P (S i)) :
    ∃ T : Finset ι → A, ∑ b ∈ u.powerset, T b = P ∧
      ∀ b ⊆ u, HasEnergyTransfer (violations 𝕜 S w t)
        (∑ i ∈ u, w i - 2 * ∑ i ∈ b, w i) (T b) := by
  obtain ⟨π, hsum, heig, hπ⟩ := exists_resolution h2 S w u (fun i hi => hS i (hu hi))
    (fun i hi j hj => hc i (hu hi) j (hu hj))
  refine ⟨fun b => P * π b, by rw [← mul_sum, hsum, mul_one], fun b hb => ?_⟩
  have hQ : Commute (violations 𝕜 S w t) (π b) :=
    hπ _ (fun i hi => commute_violations fun k hk => hc k hk i (hu hi)) b
  rw [HasEnergyTransfer, comm_apply]
  calc violations 𝕜 S w t * (P * π b) - P * π b * violations 𝕜 S w t
      = P * (violations 𝕜 S w t * π b) + P * ((∑ i ∈ u, w i • S i) * π b)
        - P * (π b * violations 𝕜 S w t) := by
        rw [← mul_assoc, violations_mul h2 hu hanti hcomm]
        noncomm_ring
    _ = P * ((∑ i ∈ u, w i • S i) * π b) := by
        rw [hQ.eq]
        abel
    _ = (∑ i ∈ u, w i - 2 * ∑ i ∈ b, w i) • (P * π b) := by
        rw [heig b hb, mul_smul_comm]

/-!

## D. The effective Hamiltonian

-/

/-- The weighted number of violated stabilizers perturbed by operators `P k`, each of which
commutes or anticommutes with every stabilizer, has a block diagonalization whose effective
Hamiltonian conserves the weighted number of violated stabilizers at every order. -/
theorem exists_conserving_of_anticommute [DecidableEq ι] {κ : Type*} [Fintype κ]
    (h2 : (2 : 𝕜) ≠ 0) {S : ι → A} (w : ι → 𝕜) {t : Finset ι} {u : κ → Finset ι}
    (hu : ∀ k, u k ⊆ t) (hS : ∀ i ∈ t, S i * S i = 1)
    (hc : ∀ i ∈ t, ∀ j ∈ t, Commute (S i) (S j)) {P : κ → A}
    (hanti : ∀ k, ∀ i ∈ u k, P k * S i = -(S i * P k))
    (hcomm : ∀ k, ∀ i ∈ t, i ∉ u k → Commute (P k) (S i)) :
    ∃ U E : A⟦X⟧, constantCoeff U = 1 ∧ constantCoeff E = violations 𝕜 S w t ∧
      (∀ n, Commute (violations 𝕜 S w t) (coeff n E)) ∧
      U * (C (violations 𝕜 S w t) + C (∑ k, P k) * X) = E * U := by
  choose T hsum hT using fun k =>
    exists_hasEnergyTransfer_of_anticommute (𝕜 := 𝕜) h2 w (hu k) hS hc (hanti k) (hcomm k)
  obtain ⟨U, E, hU, hE, -, -, hEQ, h⟩ := exists_conserving_of_hasEnergyTransfer
    (Q := violations 𝕜 S w t) (T := fun x : (k : κ) × ↥(u k).powerset => T x.1 x.2.1)
    (μ := fun x => ∑ i ∈ u x.1, w i - 2 * ∑ i ∈ x.2.1, w i)
    (fun x => hT x.1 x.2.1 (mem_powerset.mp x.2.2))
  refine ⟨U, E, hU, hE, hEQ, ?_⟩
  have hP : ∑ x : (k : κ) × ↥(u k).powerset, T x.1 x.2.1 = ∑ k, P k := by
    rw [Fintype.sum_sigma]
    exact Fintype.sum_congr _ _ fun k => (sum_coe_sort _ (T k)).trans (hsum k)
  rwa [hP] at h

/-!

## E. Operators labelled by a symplectic form

-/

/-- The operators `W v` commute when the form `ω` vanishes on their labels and anticommute
otherwise. Pauli strings labelled by their `x` and `z` bits satisfy this for the symplectic
form. -/
def CommutesUpToSign {V : Type*} (W : V → A) (ω : V → V → ZMod 2) : Prop :=
  ∀ v w, (ω v w = 0 → Commute (W v) (W w)) ∧ (ω v w ≠ 0 → W v * W w = -(W w * W v))

/-- The selection rule in terms of the form: with stabilizers `W (s i)` whose labels are
pairwise orthogonal, the operator `W p` is a sum of terms `T b`, where `b` runs over the
sets of stabilizers whose label is not orthogonal to `p`, and `T b` changes the weighted
number of violated stabilizers by the weight of those stabilizers minus twice the weight
of `b`. -/
theorem exists_hasEnergyTransfer_of_commutesUpToSign [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0)
    {V : Type*} {W : V → A} {ω : V → V → ZMod 2} (hW : CommutesUpToSign W ω) {s : ι → V}
    (w : ι → 𝕜) {t : Finset ι} (hS : ∀ i ∈ t, W (s i) * W (s i) = 1)
    (hω : ∀ i ∈ t, ∀ j ∈ t, ω (s i) (s j) = 0) (p : V) :
    ∃ T : Finset ι → A, ∑ b ∈ (t.filter fun i => ω p (s i) ≠ 0).powerset, T b = W p ∧
      ∀ b ⊆ t.filter fun i => ω p (s i) ≠ 0,
        HasEnergyTransfer (violations 𝕜 (fun i => W (s i)) w t)
          (∑ i ∈ t.filter fun i => ω p (s i) ≠ 0, w i - 2 * ∑ i ∈ b, w i) (T b) :=
  exists_hasEnergyTransfer_of_anticommute h2 w (filter_subset _ _) hS
    (fun i hi j hj => (hW _ _).1 (hω i hi j hj))
    (fun i hi => (hW _ _).2 (mem_filter.mp hi).2)
    (fun i hi hiu => (hW _ _).1 (by simpa [mem_filter, hi] using hiu))

def integerCharge (𝕜 : Type*) {A : Type*} [Field 𝕜] [Ring A] [Algebra 𝕜 A]
    (S : ι → A) (w : ι → ℤ) (t : Finset ι) := ∑ i ∈ t, (w i : 𝕜) • S i

theorem local_transfers [DecidableEq ι] (h2 : (2 : 𝕜) ≠ 0)
    {S : ι → A} (w : ι → ℤ) {t u : Finset ι} (hu : u ⊆ t)
    (hS : ∀ i ∈ t, S i * S i = 1) (hc : ∀ i ∈ t, ∀ j ∈ t, Commute (S i) (S j))
    (V : A) (outside : ∀ i ∈ t, i ∉ u → Commute V (S i)) :
    ∃ T : Finset ι → Finset ι → A,
      (∑ b ∈ u.powerset, ∑ d ∈ u.powerset, T b d) = V ∧
      ∀ b ∈ u.powerset, ∀ d ∈ u.powerset,
        HasEnergyTransfer (integerCharge 𝕜 S w t)
          ((2 * ((∑ i ∈ d, w i) - ∑ i ∈ b, w i) : ℤ) : 𝕜) (T b d) ∧
        ∀ i ∈ t, i ∉ u → Commute (T b d) (S i) := by
  obtain ⟨P,total,eigen,central⟩ := exists_resolution h2 S (fun i => (w i : 𝕜)) u
    (fun i hi => hS i (hu hi)) (fun i hi j hj => hc i (hu hi) j (hu hj))
  let E (b : Finset ι) := (∑ i ∈ u, (w i : 𝕜)) - 2 * ∑ i ∈ b, (w i : 𝕜)
  have centralS (i) (hi : i ∈ t) := central (S i) (fun j hj => hc i hi j (hu hj))
  have l : ∀ b ∈ u.powerset, integerCharge 𝕜 S w u * P b = E b • P b :=
    fun b hb => eigen b (mem_powerset.mp hb)
  have r (b) (hb : b ∈ u.powerset) : P b * integerCharge 𝕜 S w u = E b • P b := by
    have commutes : Commute (integerCharge 𝕜 S w u) (P b) :=
      Commute.sum_left _ _ _ fun i hi => (centralS i (hu hi) b).smul_left _
    exact commutes.symm.eq.trans (l b hb)
  refine ⟨fun b d => P b * V * P d,sum_blocks total V,?_⟩
  intro b hb d hd
  have out (i) (hi : i ∈ t) (hn : i ∉ u) : Commute (P b * V * P d) (S i) :=
    ((centralS i hi b).symm.mul_left (outside i hi hn)).mul_left (centralS i hi d).symm
  refine ⟨?_,out⟩
  have rest : Commute (integerCharge 𝕜 S w (t \ u)) (P b * V * P d) :=
    Commute.sum_left _ _ _ fun i hi =>
      (out i (mem_sdiff.mp hi).1 (mem_sdiff.mp hi).2).symm.smul_left _
  have splitQ : integerCharge 𝕜 S w t =
      integerCharge 𝕜 S w (t \ u) + integerCharge 𝕜 S w u :=
    (sum_sdiff hu).symm
  have h := transfer_block l r V hb hd
  rw [HasEnergyTransfer,comm_apply] at h ⊢
  rw [splitQ,add_mul,mul_add,rest.eq,add_sub_add_left_eq_sub,h]
  congr 1
  simp only [E,Int.cast_mul,Int.cast_ofNat,Int.cast_sub,Int.cast_sum]
  ring

end WeylLib.SchriefferWolff
