import WeylLib.ChiralFree
import WeylLib.ChiralModular
import WeylLib.ChiralUnique

/-! Statements for the supplied multiplicities and branching matrices. -/
namespace WeylLib.Chiral
open WeylLib.Topo Entry CategoryTheory Module
local infix:50 " ≐ " => Entry.Same

namespace Input
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)
    (k branch fusion : Array ℕ)

def multiplicity (i : Fin r × Fin r) := k[i.1.val * r + i.2.val]?.getD 0
def coefficient (values : Array ℕ) (a b x : Fin r) := values[triple a b x]?.getD 0

abbrev BoundaryCheck :=
  k.size = r*r ∧ branch.size = r*r*r ∧ fusion.size = r*r*r ∧
  (∀ i : Fin r × Fin r, multiplicity k i = if i.1 = i.2 then 1 else 0) ∧
  (∀ a b x, coefficient branch a b x = if C.N a b x then 1 else 0) ∧
  (∀ a b x, coefficient fusion a b x = if C.N a b x then 1 else 0)

abbrev NotDiagonal :=
  k.size = r*r ∧ ∃ i : Fin r × Fin r, multiplicity k i ≠ if i.1 = i.2 then 1 else 0

variable {z : ℂ}

open Symbols

theorem certified (h : C.Realizes W z)
    (s : (C.symbols z).BraidLaw (fun i j a => eval z (rev W i j a)))
    (q : ((C.symbols z).paired (fun i j a => eval z (rev W i j a))).BraidLaw
      ((C.symbols z).opposite (fun i j a => eval z (rev W i j a))))
    (pos : (C.symbols z).Positive)
    (hs : (C.symbols z).Section (fun i j a => eval z (sectionAt W i j a)))
    (hb : C.BoundaryCheck k branch fusion) :
    Diag.Verified (Realization.coherence h) s q pos hs
      (multiplicity k) (coefficient branch) (coefficient fusion) :=
  Diag.verified (Realization.coherence h) s q pos hs _ _ _
    hb.2.2.2.1 hb.2.2.2.2.1 hb.2.2.2.2.2

/-- Every candidate, even one of exactly maximal dimension, is compared to
the necessary multiplicities of an arbitrary Lagrangian algebra. -/
theorem exclude (h : C.Realizes W z)
    (q : ((C.symbols z).paired (fun i j a => eval z (rev W i j a))).BraidLaw
      ((C.symbols z).opposite (fun i j a => eval z (rev W i j a))))
    (pos : (C.symbols z).Positive)
    (rigid : (C.symbols z).RigidDiagonal (fun i j a => eval z (rev W i j a)))
    (bad : NotDiagonal (r := r) k) :
    letI := Symbols.fusion ((Realization.coherence h).pairedDuality q)
      (pos.paired (fun i j a => eval z (rev W i j a)))
    letI := q.braided
    ¬ ∃ A : LagrangianAlgebra (Family (Fin r × Fin r)), ∀ i,
      Module.finrank ℂ (point i ⟶ A.X) = multiplicity k i := by
  rintro ⟨A,ranks⟩
  obtain ⟨i,ne⟩ := bad.2
  exact ne ((ranks i).symm.trans (unique_diagonal (Realization.coherence h) q pos rigid A i))

/-- Pointed inputs can have several different Lagrangian supports. Test
necessary conditions on the candidate itself, without fixing a diagonal. -/
abbrev PointedCheck :=
  (∀ a, C.dim a = 1) ∧ (∀ a i, C.N a a i = true ↔ i = 0)

abbrev PointedRequirements (n : ℕ) :=
  multiplicity (r := r) k 0 = 1 ∧
  (∑ i : Fin r × Fin r, multiplicity k i) = r ∧
  (∀ i : Fin r × Fin r, multiplicity k i ≤ 1) ∧
  (∀ i : Fin r × Fin r, multiplicity k i ≠ 0 → ¬ ∃ t : Fin n,
    0 < t.val ∧ C.R i.1 i.1 0 * rev W i.2 i.2 0 ≐ power (generator p) t.val) ∧
  (∀ i j : Fin r × Fin r, multiplicity k i ≠ 0 → multiplicity k j ≠ 0 →
    ∃ u : Fin r × Fin r, C.N i.1 j.1 u.1 = true ∧ C.N i.2 j.2 u.2 = true ∧
      multiplicity k u ≠ 0)

theorem excludePointed {n : ℕ}
    (root : WeylLib.Topo.DoubleRep.Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (primitive : IsPrimitiveRoot z n) (h : C.Realizes W z)
    (q : ((C.symbols z).paired (fun i j a => eval z (rev W i j a))).BraidLaw
      ((C.symbols z).opposite (fun i j a => eval z (rev W i j a))))
    (pos : (C.symbols z).Positive) (small : C.PointedCheck)
    (bad : k.size = r*r ∧ ¬ C.PointedRequirements W k n) :
    letI := Symbols.fusion ((Realization.coherence h).pairedDuality q)
      (pos.paired (fun i j a => eval z (rev W i j a)))
    letI := q.braided
    ¬ ∃ A : LagrangianAlgebra (Family (Fin r × Fin r)), ∀ i,
      finrank ℂ (point i ⟶ A.X) = multiplicity k i := by
  let B := fun i j a : Fin r => eval z (rev W i j a)
  let P := (C.symbols z).paired B
  let := Symbols.fusion ((Realization.coherence h).pairedDuality q) (pos.paired B)
  let := q.braided
  rintro ⟨A,ranks⟩
  have grades (i) : finrank ℂ (A.X i) = multiplicity k i :=
    (from_point_rank i A.X).symm.trans (ranks i)
  have square (i u : Fin r × Fin r) : P.N i i u = true ↔ u = 0 := by
    change (C.N i.1 i.1 u.1 && C.N i.2 i.2 u.2) = true ↔ _
    simp [small.2,Prod.ext_iff]
  apply bad.2
  refine ⟨(grades 0).symm.trans ((from_unit_rank A.X).symm.trans A.connected),?_,?_,?_,?_⟩
  · have maximal := (maximal_iff (Realization.coherence h) q pos A.X).mp A.maximal
    have mass := pos.maximal_mass B A.X maximal
    simp [fpdim,paired,size,symbols,small.1,grades,Symbols.mass] at mass
    exact_mod_cast mass
  · intro i
    have iso : Nonempty (P.pair (point i) (point i) ≅ one (Fin r × Fin r)) := by
      apply iso_of_ranks
      intro u
      simp only [rank_path,rank_one_grade,square]
    rw [← ranks]
    exact order_two_bound A.toCondensableAlgebra _ iso.some
  · rintro i hi ⟨t,ht,e⟩
    rw [← ranks] at hi
    obtain ⟨g,ne,fixed⟩ := symmetric_product A.toCondensableAlgebra (point i) hi
    apply ne
    refine no_symmetric_product q i ?_ A.X g fixed
    intro u hu
    obtain rfl := (square i u).mp hu
    have eq := eval_same (z := z) e
    rw [eval_mul root,power_eval root,generator_eval root] at eq
    intro trivial
    exact Nat.not_dvd_of_pos_of_lt ht t.isLt
      ((primitive.pow_eq_one_iff_dvd _).mp (eq.symm.trans trivial))
  · intro i j hi hj
    rw [← ranks] at hi hj
    have := Module.nontrivial_of_finrank_pos (R := ℂ) (Nat.pos_of_ne_zero hi)
    obtain ⟨f,hf⟩ := exists_ne (0 : point i ⟶ A.X)
    have := Module.nontrivial_of_finrank_pos (R := ℂ) (Nat.pos_of_ne_zero hj)
    obtain ⟨g,hg⟩ := exists_ne (0 : point j ⟶ A.X)
    have ne := A.toCondensableAlgebra.channel_product hf hg
    have nt : Nontrivial (P.pair (point i) (point j) ⟶ A.X) := nontrivial_of_ne _ _ ne
    have := homFinite (P.pair (point i) (point j)) A.X
    have hp := (finrank_pos_iff (R := ℂ)).mpr nt
    rw [hom_rank] at hp
    by_contra! missing
    apply hp.ne'
    apply Finset.sum_eq_zero
    intro u _
    rw [rank_path,grades]
    split
    · rename_i hu
      obtain ⟨ha,hb⟩ := Bool.and_eq_true_iff.mp hu
      rw [missing u ha hb,mul_zero]
    · exact zero_mul _

end Input
end WeylLib.Chiral
