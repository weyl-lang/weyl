/-
Milestone L3. Appendix D of Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512)
identifies the sectors in Eq. (D13) with double cosets `K v K` for a boundary of type `K`.

Two labels `v`, `v'` give the same sector exactly when `v' = a v b⁻¹` with `a, b ∈ K`,
which is the orbit relation of `K × K` acting on `G`. The number of sectors is therefore
counted by Burnside's lemma:

  |K\G/K| · |K|² = Σ_{a, b ∈ K} #{v ∈ G : a v b⁻¹ = v}.
-/
import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.GroupTheory.DoubleCoset
import Mathlib.GroupTheory.GroupAction.Quotient

namespace WeylLib

namespace Sectors

variable {G : Type*} [Group G]

/-- `K × K` acts on `G` by `(a, b) • v = a v b⁻¹`. -/
@[instance_reducible]
def action (K : Subgroup G) : MulAction (K × K) G where
  smul p v := (p.1 : G) * v * ((p.2 : G))⁻¹
  one_smul v := by
    show ((1 : K) : G) * v * (((1 : K) : G))⁻¹ = v
    simp
  mul_smul p q v := by
    show ((p.1 * q.1 : K) : G) * v * (((p.2 * q.2 : K) : G))⁻¹ =
      (p.1 : G) * ((q.1 : G) * v * ((q.2 : G))⁻¹) * ((p.2 : G))⁻¹
    simp [mul_assoc]

/-- Two elements are in the same orbit exactly when they are in the same double coset. -/
theorem orbit_iff_doubleCoset (K : Subgroup G) (v w : G) :
    (letI := action K; w ∈ MulAction.orbit (K × K) v) ↔ DoubleCoset.setoid (K : Set G) K v w := by
  let _ := action K
  rw [DoubleCoset.rel_iff]
  constructor
  · rintro ⟨⟨a, b⟩, rfl⟩
    exact ⟨a, a.2, (b : G)⁻¹, K.inv_mem b.2, rfl⟩
  · rintro ⟨a, ha, b, hb, rfl⟩
    exact ⟨(⟨a, ha⟩, ⟨b⁻¹, K.inv_mem hb⟩), by show a * v * (b⁻¹)⁻¹ = a * v * b; simp⟩

open Classical in
/-- Eq. (D13) with Burnside's lemma: the number of sectors `|K\G/K|`, times `|K|²`, is
the number of triples `(a, b, v)` with `a, b ∈ K` and `a v b⁻¹ = v`. -/
theorem card_sectors [Fintype G] (K : Subgroup G) :
    (∑ p : K × K, Fintype.card {v : G // (p.1 : G) * v * ((p.2 : G))⁻¹ = v}) =
      Nat.card (DoubleCoset.Quotient (K : Set G) K) * (Fintype.card K * Fintype.card K) := by
  let _ := action K
  have burnside := MulAction.sum_card_fixedBy_eq_card_orbits_mul_card_group (K × K) G
  rw [Fintype.card_prod] at burnside
  have orbits : Fintype.card (Quotient (MulAction.orbitRel (K × K) G)) =
      Nat.card (DoubleCoset.Quotient (K : Set G) K) := by
    rw [← Nat.card_eq_fintype_card]
    refine Nat.card_congr (Quotient.congr (Equiv.refl G) fun v w => ?_)
    rw [MulAction.orbitRel_apply]
    exact (orbit_iff_doubleCoset K w v).trans
      ⟨fun h => (DoubleCoset.setoid (K : Set G) K).symm h, fun h => (DoubleCoset.setoid (K : Set G) K).symm h⟩
  rw [← orbits, ← burnside]
  exact Finset.sum_congr rfl fun p _ => Fintype.card_congr (Equiv.refl _)

end Sectors

end WeylLib
