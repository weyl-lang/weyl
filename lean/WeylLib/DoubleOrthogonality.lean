import WeylLib.DoubleTraceLabels
namespace WeylLib.Topo.DoubleRep
noncomputable section
open CategoryTheory
variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

/-- The homogeneous components span, so that the coordinate trace formula
applies without a precomputed table of representatives. -/
private lemma has_coordinates (X : DoubleRep G) :
    ∃ n, Nonempty (Coordinates (RingHom.id ℂ) X (Fin n)) := by
  classical
  let S : Set X.carrier := {x | ∃ g, ∀ a, X.data.grade a x = if a = g then x else 0}
  have span : ⊤ ≤ Submodule.span ℂ S := by
    intro x _
    rw [← X.data.total x (X.mem _)]
    apply Submodule.sum_mem
    intro g _
    exact Submodule.subset_span ⟨g,fun a => X.data.orthogonal a g x (X.mem _)⟩
  let b := Module.Basis.ofSpan span
  let := b.linearIndependent.finite
  let B := b.reindex ((@Fintype.equivFin _ (Fintype.ofFinite _)))
  have ex (i) : ∃ g, ∀ a, X.data.grade a (B i) = if a = g then B i else 0 := by
    apply Module.Basis.ofSpan_subset span
    exact ⟨_, (Module.Basis.reindex_apply ..).symm⟩
  choose d h using ex
  refine ⟨_,⟨⟨B,d,fun t => LinearMap.toMatrix B B (X.data.act t⁻¹),fun g i => h i g,?_⟩⟩⟩
  intro t
  rw [inv_inv]
  rfl

local notation "M" => (modular (G := G))
theorem orthogonal (i j : Fin (M).rank) :
    ∑ p : G × G, character ((M).representative i) p.1 p.2⁻¹ *
      character ((M).representative j) p.1 p.2 = if i = j then (Fintype.card G : ℂ) else 0 := by
  obtain ⟨_,⟨x⟩⟩ := has_coordinates ((M).representative i)
  obtain ⟨_,⟨y⟩⟩ := has_coordinates ((M).representative j)
  rw [← x.hom_character y]
  have := (M).simple i
  have := (M).simple j
  by_cases h : i = j
  · rw [ite_eq_left h,h,finrank_endomorphism_simple_eq_one ℂ _,Nat.cast_one,mul_one]
  · rw [ite_eq_right h,finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
      (fun e => h ((M).distinct _ _ ⟨e⟩)),Nat.cast_zero,mul_zero]

theorem inner (A B : LagrangianAlgebra (DoubleRep G)) :
    ∑ p : G × G, character A.X p.1 p.2⁻¹ * character B.X p.1 p.2 =
      (Fintype.card G : ℂ) * (↑(∑ i, A.multiplicity i * B.multiplicity i) : ℂ) := by
  simp only [character_expansion,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm,Nat.cast_sum,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  simp only [mul_mul_mul_comm (Nat.cast _) _ (B.multiplicity i : ℂ),← Finset.mul_sum,
    orthogonal,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,ite_true,Nat.cast_mul]
  ring
end
end WeylLib.Topo.DoubleRep
