import WeylLib.ChiralTrace

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module
noncomputable section

variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] (D : Symbols L)

/-- The Lagrangian dimension condition concerns the underlying object.
In particular, violating it excludes every possible multiplication. -/
def Maximal (V : Family (L × L)) : Prop :=
  D.close V (fun _ => LinearMap.id) ^ 2 = D.global

variable {D}

/-- Restriction multiplicities are the actual dimensions in the inverse
image of each point under the equivalence. -/
theorem LeftModule.branching (h : D.Recoupling) (a b x : L) :
    finrank ℂ ((LeftModule.free h (point x)).V a b) = if D.N b x a then 1 else 0 := by
  change finrank ℂ (∀ i : {s // D.N b s a = true}, point x i.val) = _
  rw [finrank_pi_fintype,
    ← Finset.sum_subtype (Finset.univ.filter (fun i => D.N b i a = true))
      (by simp) (fun i => finrank ℂ (point x i))]
  simp [point]

end
end WeylLib.Chiral.Symbols
