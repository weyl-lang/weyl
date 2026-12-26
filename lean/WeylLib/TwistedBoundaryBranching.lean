import WeylLib.TwistedBoundaryLines
import WeylLib.FreeHom

namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
noncomputable section
set_option maxHeartbeats 600000
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]

abbrev free (X : TwistedDouble ω) : Modules ω := (algebra ω).freeObj X

theorem branching (a : Charge ω) (g : G) :
    Module.finrank ℂ (free a.obj ⟶ induced (line ω g)) =
      if a.g=g then 1 else 0 :=
  let e : (free a.obj ⟶ induced (line ω g)) ≃ₗ[ℂ] (a.obj ⟶ obj (line ω g)) :=
    (algebra ω).freeHomLinear a.obj (induced (line ω g))
  e.finrank_eq.trans
    ((homEquiv a.obj (line ω g)).finrank_eq.trans (line_dimension ω a.g g))

instance additive (ω : Twist G) : (induce ω).Additive where
  map_add {V W} f g := by
    apply hom_ext
    change (map (f + g)).hom.f ≫ first W = ((map f).hom.f + (map g).hom.f) ≫ first W
    exact (map_first (f+g)).trans ((Preadditive.comp_add _ _ _ (first V) f g).trans
      ((congrArg₂ (· + ·) (map_first f).symm (map_first g).symm).trans
      (Preadditive.add_comp _ _ _ _ _ _).symm))

instance linear (ω : Twist G) : (induce ω).Linear ℂ where
  map_smul {V W} f z := by
    apply hom_ext
    change (map (z • f)).hom.f ≫ first W = (z • (map f).hom.f) ≫ first W
    erw [map_first,Linear.smul_comp,map_first,Linear.comp_smul]
    rfl

end
end WeylLib.Cohomology.TwistedDouble.Electric
