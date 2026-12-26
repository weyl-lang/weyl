import WeylLib.ChiralObstruction
import WeylLib.ChiralBound
import WeylLib.ChiralRotation

namespace WeylLib.Chiral
noncomputable section
namespace Symbols
open CategoryTheory Module WeylLib.Topo
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
  {B : Crossing L ℂ}

/-- Sufficient conditions for uniqueness of the multiplicity vector.
Neither uniqueness of the algebra structure nor integrality is assumed. -/
structure RigidDiagonal (D : Symbols L) (B : Crossing L ℂ) : Prop where
  blocked : ∀ a b, a ≠ b → ∀ i, (D.paired B).N (a,b) (a,b) i = true →
    (D.paired B).R (a,b) (a,b) i ≠ 1
  estimate : ∀ a, a ≠ 0 → (∀ i, D.N a a i = true → i = 0) ∨
      D.mass ≤ 2 * (D.size (a,a)).re

variable (h : D.Coherent B) (q : (D.paired B).BraidLaw (D.opposite B))
  (p : D.Positive) (r : D.RigidDiagonal B)

include h in
theorem invertible_square (a : L) (small : ∀ i, D.N a a i = true → i = 0) :
    Nonempty ((D.paired B).pair (point (a,a)) (point (a,a)) ≅ one (L × L)) := by
  apply iso_of_ranks
  rintro ⟨i,j⟩
  rw [rank_path,rank_one_grade]
  have test (b : L) : D.N a a b = true ↔ b = 0 :=
    ⟨small b,fun hb => hb.symm ▸ (h.ribbon.dual a a).mpr rfl⟩
  change (if (D.N a a i && D.N a a j) = true then 1 else 0) =
    (if (i,j) = ((0 : L),0) then 1 else 0)
  simp only [Bool.and_eq_true,test,Prod.mk.injEq]

include r in
theorem unique_diagonal :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    ∀ A : LagrangianAlgebra (Family (L × L)), ∀ i : L × L,
      finrank ℂ (point i ⟶ A.X) = if i.1 = i.2 then 1 else 0 := by
  let := fusion (h.pairedDuality q) (p.paired B)
  let := q.braided
  intro A i
  have maximal := (maximal_iff h q p A.X).mp A.maximal
  have vac : finrank ℂ (A.X 0) = 1 := (from_unit_rank A.X).symm.trans A.connected
  refine (from_point_rank i A.X).trans (p.exhaust A.X maximal ?_ i)
  rintro ⟨a,b⟩
  by_cases hab : a = b
  · subst b
    change finrank ℂ (A.X (a,a)) ≤ if a = a then 1 else 0
    rw [ite_eq_left rfl]
    by_cases ha : a = 0
    · subst a; exact vac.le
    rcases r.estimate a ha with small|large
    · obtain ⟨e⟩ := invertible_square h a small
      rw [← from_point_rank]
      exact order_two_bound A.toCondensableAlgebra _ e
    · exact p.heavy A.X maximal vac a ha large
  · change finrank ℂ (A.X (a,b)) ≤ if a = b then 1 else 0
    rw [ite_eq_right hab,← from_point_rank]
    by_contra! hp
    obtain ⟨g,nonzero,fixed⟩ := symmetric_product A.toCondensableAlgebra (point (a,b)) hp.ne'
    exact nonzero (no_symmetric_product q (a,b) (r.blocked a b hab) A.X g fixed)

end Symbols

namespace Input
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)

abbrev UniquenessCheck (n : ℕ) :=
  (∀ a b, a ≠ b → ∀ i j, C.N a a i = true → C.N b b j = true →
    ∃ k : Fin n, 0 < k.val ∧
      C.R a a i * rev W b b j ≐ power (generator p) k.val) ∧
  (∀ a, a ≠ 0 → (∀ i, C.N a a i = true → i = 0) ∨
    (C.dim a * C.dim a + C.dim a * C.dim a ≐ W.order) ∨
    ∃ i, C.dim a * C.dim a + C.dim a * C.dim a ≐ W.order + C.dim i)

theorem uniqueness {z : ℂ} {n : ℕ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (hz : IsPrimitiveRoot z n) (h : C.Realizes W z) (pos : (C.symbols z).Positive)
    (check : C.UniquenessCheck W n) :
    (C.symbols z).RigidDiagonal (fun i j a => eval z (rev W i j a)) := by
  constructor
  · rintro a b ne ⟨i,j⟩ hn
    obtain ⟨ha,hb⟩ := Bool.and_eq_true_iff.mp hn
    obtain ⟨k,hk,eq⟩ := check.1 a b ne i j ha hb
    have e := eval_same (z := z) eq
    simp only [eval_mul root,power_eval root,generator_eval root] at e
    intro one
    exact Nat.not_dvd_of_pos_of_lt hk k.isLt ((hz.pow_eq_one_iff_dvd _).mp (e.symm.trans one))
  · intro a ha
    have e : (C.symbols z).mass = (eval z W.order).re := by
      rw [← Symbols.Realization.order_eq h, ← pos.mass_eq, Complex.ofReal_re]
    rcases check.2 a ha with small|equal|⟨i,large⟩
    · exact Or.inl small
    · right
      rw [e,two_mul,← eval_same (z := z) equal,eval_add,eval_mul root,Complex.add_re]
      exact le_rfl
    · right
      have eqn := congrArg Complex.re (eval_same (z := z) large)
      simp only [eval_add,eval_mul root,Complex.add_re] at eqn
      rw [e,two_mul]
      exact (le_add_of_nonneg_right (pos.real i).1.le).trans_eq eqn.symm

end Input
end
end WeylLib.Chiral
