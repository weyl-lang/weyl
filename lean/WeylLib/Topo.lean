namespace WeylLib.Topo

universe u

/-- Abstract fusion category carrier for `fusion category` theorem parameters. -/
class FusionCategory (F : Type u) where

/-- Abstract modular tensor category carrier for `Topo` theorem parameters. -/
class ModularCategory (C : Type u) extends FusionCategory C where

/-- Abstract Lagrangian algebra in a fusion or modular tensor category `C`. -/
structure LagrangianAlgebra (C : Type u) [FusionCategory C] where

end WeylLib.Topo
