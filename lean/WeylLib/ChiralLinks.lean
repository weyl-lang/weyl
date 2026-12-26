import WeylLib.ChiralMonodromy
import WeylLib.ChiralObstruction
import WeylLib.ChiralTrace

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]
  {D : Symbols L} {B : Crossing L ℂ} (q : (D.paired B).BraidLaw (D.opposite B))

include q in
/-- Close the actual composite of the two braidings. Only the multiplicity
rank and the scalar on each channel enter the trace, so basis choices cancel. -/
theorem close_crossings (a b : L × L) :
    let P := D.paired B
    D.close (P.pair (point a) (point b))
      (app (P.cross P.R (point a) (point b) ≫ P.cross P.R (point b) (point a))) =
      D.hopf B a b := by
  dsimp only
  unfold hopf close
  apply Finset.sum_congr rfl
  intro i _
  rw [monodromy q,map_smul,LinearMap.trace_id,rank_path]
  simp only [crossing,LinearMap.smul_comp,LinearMap.id_comp,map_smul,LinearMap.trace_id,
    smul_eq_mul,paths,rank_ofRanks,paired,Bool.and_eq_true]
  ring

include q in
theorem close_kink (a : L × L) :
    let P := D.paired B
    D.close (P.pair (point a) (point a)) (app (P.cross P.R (point a) (point a))) =
    D.kink B a := by
  dsimp only
  unfold kink close
  apply Finset.sum_congr rfl
  intro i _
  rw [exchange_scalar q,map_smul,LinearMap.trace_id,rank_path]
  simp only [crossing,map_smul,LinearMap.trace_id,smul_eq_mul,paths,
    rank_ofRanks,paired,Bool.and_eq_true]

variable {d t : L × L → ℂ} {S : L × L → L × L → ℂ} {order : ℂ}
  (h : D.Realization B d t S order)

include q h in
theorem Realization.link (a b : L × L) :
    let P := D.paired B
    letI := P.monoidal q.toFusion
    letI := q.braided
    D.close (point a ⊗ point b)
      (app ((β_ (point a) (point b)).hom ≫ (β_ (point b) (point a)).hom)) = S a b :=
  (close_crossings q a b).trans (h.pairing a b)

end
end WeylLib.Chiral.Symbols
