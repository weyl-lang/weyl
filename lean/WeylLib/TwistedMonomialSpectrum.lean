import WeylLib.TwistedMonomialBoundary

/-! The intrinsic rank formula suffices when checking an action on the
labels alone. Checking a supplied boundary still compares the fusion table. -/
namespace WeylLib.Cohomology.TwistedDouble.MonomialData.Valid
open CategoryTheory MonoidalCategory Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G I : Type} [Group G] [Fintype G] [DecidableEq G]
  {D : MonomialData G I} {n : ℕ} {z : ℂˣ} {phi : Value}

theorem intrinsic [Fintype I] (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
    (root : eval (z:ℂ) phi + (z:ℂ)^phi.length = 0)
    (pos : 0 < phi.length) (size : ∑ i, (D.dim i)^2 = Fintype.card G ^ 2) :
    D.Realization z (h.X ζ) (fun i j k => D.rank n i j k) where
  simple := h.simple ζ
  complete := complete_of_dimension _ (h.simple ζ) (h.distinct_obj ζ) (by
    change ∑ i, (Fintype.card (Fin (D.dim i)))^2 = _
    simpa using size)
  distinct := h.distinct_obj ζ
  dimension i := congrArg Nat.cast (Fintype.card_fin (D.dim i))
  channels i j k := Valid.fusion i j k h ζ
  spin := h.spin_eq ζ root pos
  link := h.link_eq ζ root pos

end
end WeylLib.Cohomology.TwistedDouble.MonomialData.Valid
