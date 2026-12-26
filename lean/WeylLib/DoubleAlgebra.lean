import WeylLib.DoubleBoundary

/-! Concrete channel formulas for the multiplication and unit of subgroup boundaries.
The existence, connectedness, commutativity, separability and maximality proofs are
already packaged in `DoubleRep.boundary`. Here we identify the maps on the channel
basis so that their internal modules can be computed. -/

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

structure BoundaryData (G : Type) [Group G] where
  H : Subgroup G
  [fin : Fintype H]
  ω : H → H → ℂˣ
  cocycle : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d)
  normalized : ∀ a, ω 1 a = 1

attribute [instance] BoundaryData.fin

namespace BoundaryData

variable (B : BoundaryData G)

abbrev A := boundary B.H B.ω B.cocycle B.normalized
abbrev Modules := B.A.toCondensableAlgebra.Modules
abbrev V := channelSpace B.H B.ω

def basis (x : B.H) (g : G) : B.V :=
  ⟨channel B.H B.ω x g, Submodule.subset_span ⟨(x,g),rfl⟩⟩

theorem ext {W : Type} [AddCommGroup W] [Module ℂ W] {f g : B.V →ₗ[ℂ] W}
    (eq : ∀ x t, f (B.basis x t) = g (B.basis x t)) : f = g := by
  apply LinearMap.ext
  rintro ⟨y,hy⟩
  induction hy using Submodule.span_induction with
  | mem y hy => obtain ⟨⟨x,t⟩,rfl⟩ := hy; exact eq x t
  | zero => exact (map_zero f).trans (map_zero g).symm
  | add a b ha hb ea eb =>
    exact (map_add f ⟨a,ha⟩ ⟨b,hb⟩).trans
      ((congrArg₂ (· + ·) ea eb).trans (map_add g _ _).symm)
  | smul z a ha ea =>
    exact (map_smul f z ⟨a,ha⟩).trans
      ((congrArg (z • ·) ea).trans (map_smul g _ _).symm)

theorem unit_eval : (lin η[B.A.X] (1 : ℂ) : B.V).val = 1 := by
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  let M := DoubleRealization.model B.H B.ω B.cocycle B.normalized Quotient.out
    (transversal B.H) ((regMaps (reg G)).finrank_eq.trans (DoubleModule.end_dimension G))
    (channels B.H B.ω B.cocycle)
  have e := M.unit_eval
  change (value _ (vacuum G ≫ M.unit)).val = 1 at e
  rw [value_comp,value_vac] at e
  exact e

theorem prod_eval (x y : B.V) :
    (lin μ[B.A.X] (x ⊗ₜ[ℂ] y) : B.V).val = x.val * y.val := by
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  let M := DoubleRealization.model B.H B.ω B.cocycle B.normalized Quotient.out
    (transversal B.H) ((regMaps (reg G)).finrank_eq.trans (DoubleModule.end_dimension G))
    (channels B.H B.ω B.cocycle)
  obtain ⟨u,rfl⟩ := (value B.A.X).surjective x
  obtain ⟨v,rfl⟩ := (value B.A.X).surjective y
  have e := M.prod_eval u v
  change (lin μ[B.A.X] (value _ (tensorValue B.A.X B.A.X (u ⊗ₜ[ℂ] v))) : B.V).val = _ at e
  rw [pureValue] at e
  exact e

theorem product (x y : B.H) (g : G) :
    lin μ[B.A.X] (B.basis x g ⊗ₜ[ℂ] B.basis y g) =
      (B.ω x y : ℂ) • B.basis (x*y) g := by
  apply Subtype.ext
  rw [prod_eval]
  exact channel_mul _ _ B.cocycle _ _ _

theorem grade (x : B.H) (a g : G) :
    B.A.X.data.grade a (B.basis x g) =
      if source x.val g = a then B.basis x g else 0 := by
  apply Subtype.ext
  change flux B.H a (channel B.H B.ω x g) = _
  rw [flux_channel _ _ B.cocycle]
  split <;> rfl

theorem act (x : B.H) (g t : G) :
    B.A.X.data.act t (B.basis x g) = B.basis x (g*t) :=
  Subtype.ext (right_channel _ _ B.cocycle _ _ _)

theorem shift (x h : B.H) (g : G) :
    B.basis x (h.val*g) = (phase B.ω x h : ℂ) • B.basis (source x h) g :=
  Subtype.ext (channel_shift _ _ B.cocycle _ _ _)

end BoundaryData
end
end WeylLib.Topo.DoubleRep
