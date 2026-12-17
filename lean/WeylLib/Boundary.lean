import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.Matrix.Permutation
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.LinearCombination
/-
Milestone L2, first half. Theorem V.5 of
Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512) applies to every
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

structure Consistent [Fintype G] [DecidableEq G] (A : Ribbon G k) : Prop where
  idempotent : mul A A = A
  vacuum_fixed : mul A vacuum = vacuum
  s_fixed : S A = A
  t_fixed : T A = A

theorem boundary_consistent [Fintype G] [DecidableEq G] [CharZero k]
    (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H] : Consistent (boundary (k := k) H) :=
  ⟨boundary_idempotent H, boundary_vacuum H, boundary_S H, boundary_T H⟩

section Condensation

variable [Fintype G] {ι : Type*} [Fintype ι]

theorem mul_sum_left (P : ι → Ribbon G k) (B : Ribbon G k) :
    mul (∑ i, P i) B = ∑ i, mul (P i) B := by
  funext p
  simp only [mul, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

theorem mul_sum_right (B : Ribbon G k) (P : ι → Ribbon G k) :
    mul B (∑ i, P i) = ∑ i, mul B (P i) := by
  funext p
  simp only [mul, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

theorem condensed_projector [DecidableEq ι] (P : ι → Ribbon G k)
    (orthogonal : ∀ i j, mul (P i) (P j) = if i = j then P i else 0) :
    mul (∑ i, P i) (∑ i, P i) = ∑ i, P i := by
  simp [mul_sum_left, mul_sum_right, orthogonal]

theorem condensed_vacuum [DecidableEq G] [DecidableEq ι] (P : ι → Ribbon G k) (unit : ι)
    (action : ∀ i, mul (P i) vacuum = if i = unit then vacuum else 0) :
    mul (∑ i, P i) vacuum = vacuum := by
  simp [mul_sum_left, action]

def torusState (A : Ribbon G ℂ) : EuclideanSpace ℂ (G × G) := WithLp.toLp 2 A

private theorem relabel_fixed (e : Equiv.Perm (G × G)) (A : Ribbon G ℂ)
    (unit : ‖torusState A‖ = 1)
    (overlap : inner ℂ (torusState (A ∘ e)) (torusState A) = 1) : A ∘ e = A := by
  have normed : ‖torusState (A ∘ e)‖ = ‖torusState A‖ := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    simp only [EuclideanSpace.norm_sq_eq]
    exact Equiv.sum_comp e (fun i => ‖A i‖ ^ 2)
  exact congrArg (WithLp.ofLp) ((inner_eq_one_iff_of_norm_eq_one (normed.trans unit) unit).mp overlap)

theorem modular_fixed_of_overlaps (A : Ribbon G ℂ) (unit : ‖torusState A‖ = 1)
    (s : inner ℂ (torusState (S A)) (torusState A) = 1)
    (t : inner ℂ (torusState (T A)) (torusState A) = 1) : S A = A ∧ T A = A := by
  let turn : Equiv.Perm (G × G) :=
    { toFun := fun p => (p.2⁻¹, p.1), invFun := fun p => (p.2, p.1⁻¹)
      left_inv := by rintro ⟨a,b⟩; simp
      right_inv := by rintro ⟨a,b⟩; simp }
  let shear : Equiv.Perm (G × G) :=
    { toFun := fun p => (p.1, p.1⁻¹ * p.2), invFun := fun p => (p.1, p.1 * p.2)
      left_inv := by rintro ⟨a,b⟩; simp
      right_inv := by rintro ⟨a,b⟩; simp }
  exact ⟨relabel_fixed turn A unit s, relabel_fixed shear A unit t⟩

end Condensation

abbrev ToricGroup := Multiplicative (ZMod 2)

open scoped Classical in
theorem toric_consistency_iff [CharZero k] (A : Ribbon ToricGroup k) :
    Consistent A ↔ A = boundary ⊥ ∨ A = boundary ⊤ := by
  constructor
  · intro h
    let m : ToricGroup := Multiplicative.ofAdd 1
    have hm : m ≠ 1 := by decide
    have inv : m⁻¹ = m := by decide
    have elems : (Finset.univ : Finset ToricGroup) = {1, m} := by decide
    have casesG : ∀ g : ToricGroup, g = 1 ∨ g = m := by decide
    have size : Fintype.card ToricGroup = 2 := by decide
    have swap : A (1, m) = A (m, 1) := by
      simpa [S] using congrFun h.s_fixed (m, 1)
    have shear : A (m, m) = A (m, 1) := by
      simpa [T, inv] using congrFun h.t_fixed (m, 1)
    have vac := congrFun h.vacuum_fixed (1, 1)
    have idem := congrFun h.idempotent (m, 1)
    simp [mul, vacuum, elems, size, Ne.symm hm, swap] at vac
    simp [mul, elems, Ne.symm hm, inv, shear] at idem
    have norm : A (1, 1) + A (m, 1) = 1 := by linear_combination 2 * vac
    have roots : A (m, 1) * (2 * A (m, 1) - 1) = 0 := by linear_combination idem
    rcases mul_eq_zero.mp roots with zero | half
    · left
      have unit : A (1, 1) = 1 := by simpa [zero] using norm
      funext ⟨g, t⟩
      rcases casesG g with rfl | rfl <;> rcases casesG t with rfl | rfl <;>
        simp [boundary, hm, zero, unit, swap, shear]
    · right
      have val : A (m, 1) = (2 : k)⁻¹ := by linear_combination half / 2
      have unit : A (1, 1) = (2 : k)⁻¹ := by linear_combination norm - half / 2
      funext ⟨g, t⟩
      rcases casesG g with rfl | rfl <;> rcases casesG t with rfl | rfl <;>
        simp [boundary, size, val, unit, swap, shear]
  · rintro (rfl | rfl) <;> apply boundary_consistent

def regularMatrix [DecidableEq G] (A : Ribbon G k) : Matrix (G × G) (G × G) k :=
  fun p q => if p.1 = q.1 then A (p.1, p.2 * q.2⁻¹) else 0

theorem regularMatrix_injective [DecidableEq G] : Function.Injective (regularMatrix (G := G) (k := k)) := by
  intro A B h
  funext ⟨g, x⟩
  simpa [regularMatrix] using congrArg (fun M : Matrix (G × G) (G × G) k => M (g,x) (g,1)) h

theorem regularMatrix_apply [Fintype G] [DecidableEq G] (A B : Ribbon G k) :
    (regularMatrix A).mulVec B = mul A B := by
  funext ⟨g, h⟩
  simp only [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, regularMatrix, ite_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, mul]
  let e : G ≃ G := (Equiv.inv G).trans (Equiv.mulLeft h)
  simpa [e, mul_assoc] using (e.sum_comp (fun x => A (g,x) * B (g,x⁻¹ * h)))

open scoped Classical in
theorem boundary_relabel_unitary [Fintype G] [DecidableEq G] (e : G ≃* G) (H : Subgroup G) :
    ∃ U : Matrix.unitaryGroup (G × G) ℂ,
      U.val * regularMatrix (boundary H) =
        regularMatrix (boundary (H.map e.toMonoidHom)) * U.val := by
  classical
  let σ : Equiv.Perm (G × G) := e.symm.toEquiv.prodCongr e.symm.toEquiv
  refine ⟨⟨σ.permMatrix ℂ, ?_⟩, ?_⟩
  · rw [Matrix.mem_unitaryGroup_iff, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_permMatrix,
      ← Matrix.permMatrix_mul, inv_mul_cancel, Matrix.permMatrix_one]
  · change σ.toPEquiv.toMatrix * _ = _ * σ.toPEquiv.toMatrix
    rw [PEquiv.toMatrix_toPEquiv_mul, PEquiv.mul_toMatrix_toPEquiv]
    ext ⟨a,b⟩ ⟨c,d⟩
    change (if e.symm a = c then boundary H (e.symm a, e.symm b * d⁻¹) else 0) =
      if a = e c then boundary (H.map e.toMonoidHom) (a, b * (e d)⁻¹) else 0
    simp only [boundary, ← Nat.card_eq_fintype_card]
    have card : Nat.card H = Nat.card (H.map e.toMonoidHom) := Nat.card_congr (e.subgroupMap H).toEquiv
    rw [card]
    simp only [Subgroup.mem_map_equiv, map_mul, map_inv, e.symm_apply_apply, e.symm_apply_eq]

theorem klein_factor_boundaries_distinct :
    (⊤ : Subgroup ToricGroup).prod (⊥ : Subgroup ToricGroup) ≠
      (⊥ : Subgroup ToricGroup).prod (⊤ : Subgroup ToricGroup) := by
  intro h
  have m : (Multiplicative.ofAdd (1 : ZMod 2), (1 : ToricGroup)) ∈
      (⊤ : Subgroup ToricGroup).prod (⊥ : Subgroup ToricGroup) := ⟨Subgroup.mem_top _, Subgroup.one_mem _⟩
  rw [h] at m
  exact (by decide : Multiplicative.ofAdd (1 : ZMod 2) ≠ 1) m.1

open scoped Classical in
theorem klein_factor_boundaries_unitary :
    ∃ U : Matrix.unitaryGroup ((ToricGroup × ToricGroup) × (ToricGroup × ToricGroup)) ℂ,
      U.val * regularMatrix (boundary ((⊤ : Subgroup ToricGroup).prod (⊥ : Subgroup ToricGroup))) =
      regularMatrix (boundary ((⊥ : Subgroup ToricGroup).prod (⊤ : Subgroup ToricGroup))) * U.val := by
  let e : ToricGroup × ToricGroup ≃* ToricGroup × ToricGroup := MulEquiv.prodComm
  have h : ((⊤ : Subgroup ToricGroup).prod (⊥ : Subgroup ToricGroup)).map e.toMonoidHom =
      (⊥ : Subgroup ToricGroup).prod (⊤ : Subgroup ToricGroup) := by
    ext ⟨a,b⟩
    rw [Subgroup.mem_map_equiv]
    exact and_comm
  obtain ⟨U, hu⟩ := boundary_relabel_unitary e ((⊤ : Subgroup ToricGroup).prod ⊥)
  exact ⟨U, by convert! hu using 2 <;> rw [h]⟩

end Ribbon

end WeylLib
