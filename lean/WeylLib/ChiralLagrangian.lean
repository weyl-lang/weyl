import WeylLib.ChiralFusion
import WeylLib.ChiralSection
import WeylLib.ChiralMod

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module WeylLib.Topo
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
  {B : Crossing L ℂ} (h : D.Coherent B) (s : D.BraidLaw B)
  (q : (D.paired B).BraidLaw (D.opposite B)) (p : D.Positive)

omit [DecidableEq L] in
include p in
theorem Positive.closed (B : Crossing L ℂ) (X : Family (L × L)) :
    ↑((D.paired B).fpdim X) = D.close X (fun _ => LinearMap.id) := by
  rw [close_id,fpdim,Complex.ofReal_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.ofReal_mul,Complex.ofReal_natCast,((p.paired B).real i).2]
  rfl

theorem maximal_iff (X : Family (L × L)) :
    let F := fusion (h.pairedDuality q) (p.paired B)
    F.fpdim X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 ↔ D.Maximal X := by
  change (D.paired B).fpdim X ^ 2 = ∑ i,
    (D.paired B).fpdim (point ((Fintype.equivFin (L × L)).symm i)) ^ 2 ↔ _
  simp only [dim_point]
  rw [Equiv.sum_comp (Fintype.equivFin (L × L)).symm
      (fun i => ((D.paired B).dim i).re ^ 2),← Complex.ofReal_inj,
      Complex.ofReal_pow,p.closed,Complex.ofReal_sum]
  simp only [Complex.ofReal_pow,fun i => ((p.paired B).real i).2]
  rfl

namespace Diag
variable {σ : L → L → L → ℂ} (hs : D.Section σ)

/-- The actual commutative monoid in the braided product. Both bimodule
identities use its tensor product and associator on arbitrary multiplicities. -/
def lagrangian :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    LagrangianAlgebra (Family (L × L)) := by
  letI := fusion (h.pairedDuality q) (p.paired B)
  letI := q.braided
  refine {
    toCommMon := commutative s q
    connected := ?_
    splitMul := sectionMap D B σ
    split_id := section_product s hs
    linear_left := linear_left s q hs
    linear_right := linear_right s q hs
    maximal := (maximal_iff h q p (carrier L)).mpr ?_ }
  · change finrank ℂ (one (L × L) ⟶ carrier L) = 1
    rw [from_unit_rank,rank]
    exact ite_eq_left (show (0 : L × L).1 = (0 : L × L).2 from rfl)
  · rw [Maximal,global_eq,close_id,Fintype.sum_prod_type]
    simp only [rank]
    simp [size]

end Diag
end
end WeylLib.Chiral.Symbols
