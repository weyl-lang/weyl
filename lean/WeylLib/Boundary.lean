/-
Milestone L2, first half: Theorem V.5 of arXiv:2504.19512 for every
finite group. For a subgroup `H` of `G` the element

  A_H = 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]

satisfies the four consistency conditions of a gapped boundary:
`A_H A_H = A_H`, `A_H Ω = Ω`, `S[A_H] = A_H`, `T[A_H] = A_H`.
-/
import WeylLib.Ribbon

namespace WeylLib

namespace Ribbon

variable {G : Type*} [Group G] {k : Type*} [Field k]

section invariance

variable (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]

/-- `S[A_H] = A_H`. -/
theorem boundary_S : S (boundary (k := k) H) = boundary H := by
  funext p
  rcases p with ⟨g, h⟩
  simp only [S, boundary, H.inv_mem_iff]
  simp only [and_comm]

/-- `T[A_H] = A_H`. -/
theorem boundary_T : T (boundary (k := k) H) = boundary H := by
  funext p
  rcases p with ⟨g, h⟩
  simp only [T, boundary]
  by_cases hg : g ∈ H
  · have : g⁻¹ * h ∈ H ↔ h ∈ H := H.mul_mem_cancel_left (H.inv_mem hg)
    simp only [hg, this]
  · simp only [hg, false_and]

end invariance

section products

variable [Fintype G] [DecidableEq G] [CharZero k]
variable (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]

omit [DecidableEq G] [CharZero k] in
/-- `Σ_{x ∈ H} c = |H| c`. -/
theorem sum_mem (c : k) : (∑ x : G, if x ∈ H then c else 0) = (Fintype.card H : k) * c := by
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, Fintype.card_subtype]

omit [Fintype G] [DecidableEq G] [DecidablePred (· ∈ H)] in
theorem card_ne_zero : (Fintype.card H : k) ≠ 0 :=
  Nat.cast_ne_zero.mpr Fintype.card_ne_zero

omit [DecidableEq G] in
/-- `A_H A_H = A_H`. -/
theorem boundary_idempotent : mul (boundary (k := k) H) (boundary H) = boundary H := by
  funext p
  rcases p with ⟨g, h⟩
  show (∑ x : G, boundary (k := k) H (g, x) * boundary H (g, x⁻¹ * h)) = boundary H (g, h)
  by_cases hg : g ∈ H
  · by_cases hh : h ∈ H
    · have step : ∀ x : G, boundary (k := k) H (g, x) * boundary H (g, x⁻¹ * h) =
          (if x ∈ H then (Fintype.card H : k)⁻¹ * (Fintype.card H : k)⁻¹ else 0) := by
        intro x
        by_cases hx : x ∈ H
        · have : x⁻¹ * h ∈ H := H.mul_mem (H.inv_mem hx) hh
          simp [boundary, hg, hx, this]
        · simp [boundary, hx]
      rw [Finset.sum_congr rfl (fun x _ => step x), sum_mem]
      have ne := card_ne_zero (k := k) H
      simp only [boundary, hg, hh, and_self, ite_true]
      field_simp
    · have step : ∀ x : G, boundary (k := k) H (g, x) * boundary H (g, x⁻¹ * h) = 0 := by
        intro x
        by_cases hx : x ∈ H
        · have : x⁻¹ * h ∉ H := fun m => hh ((H.mul_mem_cancel_left (H.inv_mem hx)).mp m)
          simp [boundary, this]
        · simp [boundary, hx]
      rw [Finset.sum_congr rfl (fun x _ => step x), Finset.sum_const_zero]
      simp [boundary, hh]
  · simp [boundary, hg]

/-- `A_H Ω = Ω`. -/
theorem boundary_vacuum : mul (boundary (k := k) H) vacuum = vacuum := by
  funext p
  rcases p with ⟨g, h⟩
  show (∑ x : G, boundary (k := k) H (g, x) * vacuum (g, x⁻¹ * h)) = vacuum (g, h)
  by_cases hg : g = 1
  · subst hg
    have step : ∀ x : G, boundary (k := k) H ((1 : G), x) * vacuum ((1 : G), x⁻¹ * h) =
        (if x ∈ H then (Fintype.card H : k)⁻¹ * (Fintype.card G : k)⁻¹ else 0) := by
      intro x
      by_cases hx : x ∈ H
      · simp [boundary, vacuum, hx, H.one_mem]
      · simp [boundary, hx]
    rw [Finset.sum_congr rfl (fun x _ => step x), sum_mem]
    have ne := card_ne_zero (k := k) H
    simp only [vacuum, ite_true]
    field_simp
  · simp [vacuum, hg]

end products

end Ribbon

end WeylLib
