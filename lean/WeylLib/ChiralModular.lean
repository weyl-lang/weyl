import WeylLib.ChiralPresentation
import WeylLib.ChiralCenter
import WeylLib.ChiralLinks
import WeylLib.ChiralRotation

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory WeylLib.Topo WeylLib.Topo.ModularCategory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    {B : Crossing L ℂ} {d t : L × L → ℂ} {S : L × L → L × L → ℂ} {order : ℂ}
    (h : D.Realization B d t S order) (q : (D.paired B).BraidLaw (D.opposite B))
    (r : (D.paired B).Rotation) (p : D.Positive)

@[instance_reducible] def Realization.bulk : ModularCategory (Family (L × L)) :=
  modular q r (h.coherence.pairedDuality q) (p.paired B)

theorem linkT_eq (a : L × L) :
    letI := h.bulk q r p
    linkT (M := h.bulk q r p) (Fintype.equivFin (L × L) a) = t a := by
  let := h.bulk q r p
  let P := D.paired B
  change (linkTrace (P.cross P.R (point ((Fintype.equivFin (L × L)).symm
    (Fintype.equivFin (L × L) a))) (point ((Fintype.equivFin (L × L)).symm
      (Fintype.equivFin (L × L) a)))) / ↑(P.fpdim (point ((Fintype.equivFin (L × L)).symm
        (Fintype.equivFin (L × L) a))))) = t a
  rw [Equiv.symm_apply_apply,p.closed,h.dimension]
  apply (div_eq_iff (h.nonzero a)).mpr
  exact (concrete_trace B p (P.cross P.R (point a) (point a))).trans
    ((close_kink q a).trans (h.twists a))

theorem linkS_eq (a b : L × L) :
    letI := h.bulk q r p
    linkS (M := h.bulk q r p) (Fintype.equivFin (L × L) a) (Fintype.equivFin (L × L) b) = S a b := by
  let := h.bulk q r p
  let P := D.paired B
  let X := fun a => point ((Fintype.equivFin (L × L)).symm (Fintype.equivFin (L × L) a))
  change linkTrace (P.cross P.R (X a) (X b) ≫ P.cross P.R (X b) (X a)) = S a b
  unfold X
  rw [Equiv.symm_apply_apply,Equiv.symm_apply_apply]
  exact (concrete_trace B p (P.cross P.R (point a) (point b) ≫ P.cross P.R (point b) (point a))).trans
    ((close_crossings q a b).trans (h.pairing a b))

def Realization.presentation : Presentation t S where
  M := h.bulk q r p
  data := by
    letI := h.bulk q r p
    refine {
      labels := Fintype.equivFin (L × L)
      iso := ?_
      complete := fun Y _ => simple_label Y
      unit := ?_
      spin := linkT_eq h q r p
      link := Or.inr (linkS_eq h q r p) }
    · intro i
      exact eqToIso (congrArg point ((Fintype.equivFin (L × L)).symm_apply_apply i).symm)
    · exact iso_of_ranks (point 0) (one (L × L))
        (fun i => (rank_ofRanks _ i).trans (rank_one_grade i).symm)

end
end WeylLib.Chiral.Symbols
