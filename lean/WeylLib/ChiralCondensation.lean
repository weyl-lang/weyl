import WeylLib.ChiralLagrangian
import WeylLib.ChiralInduced
import WeylLib.ChiralEmbedding

/-! Restriction to the vacuum row is the right adjoint of induction from
the first factor. The latter is a composite of strong monoidal functors
for the relative tensor product of all left modules. -/
namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory Module WeylLib.Topo
open scoped CondensableAlgebra
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
  {B : Crossing L ℂ} (h : D.Coherent B) (s : D.BraidLaw B)
  (q : (D.paired B).BraidLaw (D.opposite B)) (p : D.Positive)
  {σ : L → L → L → ℂ} (hs : D.Section σ)

def boundary :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    (lagrangian h s q p hs).toCondensableAlgebra.Modules ≌ Family L := by
  letI := fusion (h.pairedDuality q) (p.paired B)
  letI := q.braided
  let A := (lagrangian h s q p hs).toCondensableAlgebra
  exact (induced A (Vacuum.adjunction L) (row_equivalence s q h.recouple)).symm

def monoidal :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    letI := fusion (h.duality s) p
    letI := (lagrangian h s q p hs).toCondensableAlgebra.moduleMonoidal
    Strong (boundary h s q p hs) := by
  letI := fusion (h.pairedDuality q) (p.paired B)
  letI := q.braided
  letI := fusion (h.duality s) p
  let A := (lagrangian h s q p hs).toCondensableAlgebra
  letI : (Vacuum.embed L).Monoidal :=
    Vacuum.monoidal s q (h.ribbon.triangle 0 0 0 ((s.vacuum _ _).mpr rfl)).2
  exact WeylLib.Chiral.strong A (Vacuum.adjunction L) (row_equivalence s q h.recouple)

end
end WeylLib.Chiral.Symbols.Diag
