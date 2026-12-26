import WeylLib.DoubleModulesHeckeCoherence
import WeylLib.DoubleModulesRepTensor

/-! Strong monoidal identification of each subgroup boundary. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


open Relative Corner

structure MonoidalEquivalence (B : BoundaryData G) (C : Type 1)
    [Category.{0} C] [MonoidalCategory C] where
  equivalence : B.Modules ≌ C
  strong : equivalence.functor.Monoidal

def Electric.tensorEquivalence (triv : ∀ x : B.H, x = 1) :
    MonoidalEquivalence B (VecG G) :=
  ⟨Electric.equivalence triv,Electric.strong triv⟩

def Magnetic.tensorEquivalence (all : ∀ x : G, x ∈ B.H) :
    MonoidalEquivalence B (RepG G) :=
  ⟨Magnetic.equivalence all,Magnetic.strong all⟩

def Hecke.tensorEquivalence (B : BoundaryData G) :
    MonoidalEquivalence B (Hecke B) :=
  ⟨Hecke.equivalence B,Hecke.strong B⟩

end
end WeylLib.Topo.DoubleRep.BoundaryData
