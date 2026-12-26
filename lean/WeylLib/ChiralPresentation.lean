import WeylLib.ChiralDecompose
import WeylLib.SymmetryPresentation

namespace WeylLib.Chiral.Symbols
open WeylLib.Topo

/-- The concrete category is part of the presentation, not an input. -/
structure Presentation {L : Type} [Zero L] [DecidableEq L]
    (t : L → ℂ) (S : L → L → ℂ) where
  M : ModularCategory (Family L)
  data : letI := M; Symmetry.Presentation point t S

end WeylLib.Chiral.Symbols
