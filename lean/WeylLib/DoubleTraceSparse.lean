import WeylLib.DoubleSymbols

/-!
# Sparse character sums

The kernel can evaluate the inner products on a supplied support. Coverage
and absence of duplicate indices are checked independently. Fusion rows
may repeat indices, in which case their coefficients are added.
-/
namespace WeylLib.Topo.DoubleRep.TraceInput.Sparse
open RibbonCheck
noncomputable section

variable {I : Type} {phi : Value} {z : ℂ}
  (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)

/-- Dot product in the order specified by an index list. -/
def dot (p : Value) (xs : List I) (a b : I → Value) :=
  Scalar.dot p (fun t => a (xs.get t)) (fun t => b (xs.get t))

include root pos in
private theorem dot_eval (xs : List I) (a b : I → Value) (hb : ∀ i, (b i).length = phi.length) :
    Scalar.eval z (dot phi xs a b) =
      (xs.map fun i => Scalar.eval z (a i) * Scalar.eval z (b i)).sum := by
  unfold dot
  rw [(Scalar.dot_eval z root pos _ _ (fun _ => hb _)).2, ← Fin.sum_ofFn]
  have eq (f : I → ℂ) : List.ofFn (fun t => f (xs.get t)) = xs.map f := by
    rw [← Function.comp_def, ← List.map_ofFn, List.ofFn_get]
  exact congrArg List.sum (eq (fun i => Scalar.eval z (a i) * Scalar.eval z (b i)))

include root pos in
lemma support [Fintype I] [DecidableEq I] (xs : List I) (a b : I → Value)
    (hb : ∀ i, (b i).length = phi.length)
    (nd : xs.Nodup) (cover : ∀ i, a i ≠ List.replicate phi.length 0 → i ∈ xs) :
    Scalar.eval z (dot phi xs a b) = ∑ i, Scalar.eval z (a i) * Scalar.eval z (b i) := by
  rw [dot_eval root pos xs a b hb, ← List.sum_toFinset _ nd]
  apply Finset.sum_subset (Finset.subset_univ _)
  intro i _ h
  have zero : a i = List.replicate phi.length 0 :=
    Classical.byContradiction fun ne => h (List.mem_toFinset.mpr (cover i ne))
  rw [zero, Scalar.zero, zero_mul]

/-- Multiplicity of one output in the proposed fusion row. -/
def coeff [DecidableEq I] (xs : List (I × ℕ)) (i : I) :=
  (xs.map fun p => if i = p.1 then p.2 else 0).sum

/-- The character of a direct sum specified by a fusion row. -/
def combination (p : Value) (xs : List (I × ℕ)) (f : I → Value) :=
  dot p xs (fun q => [(q.2 : ℚ)]) (fun q => f q.1)

include root pos in
lemma expansion [Fintype I] [DecidableEq I] (xs : List (I × ℕ)) (f : I → Value)
    (hf : ∀ i, (f i).length = phi.length) :
    Scalar.eval z (combination phi xs f) =
      ∑ i, (coeff xs i : ℂ) * Scalar.eval z (f i) := by
  unfold combination
  rw [dot_eval root pos _ _ _ (fun _ => hf _)]
  induction xs with
  | nil => simp [coeff]
  | cons p xs ih =>
    simp only [List.map_cons,List.sum_cons,ih]
    have cons (i : I) : coeff (p::xs) i = (if i = p.1 then p.2 else 0) + coeff xs i :=
      by simp [coeff]
    simp [cons,add_mul,Finset.sum_add_distrib,ite_mul,Scalar.eval]

end
end WeylLib.Topo.DoubleRep.TraceInput.Sparse
