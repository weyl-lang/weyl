import WeylLib.TwistedMonomialRank

/-! Combining the monomial simple objects with the electric boundary model.
The same graded bases realize the inverse links, fusion channels, algebra
multiplicities, and every non-vacuum branching column. -/
namespace WeylLib.Cohomology.TwistedDouble.MonomialData
open CategoryTheory MonoidalCategory Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G I : Type} [Group G] [Fintype G] [DecidableEq G]
  {D : MonomialData G I} {n : ℕ} {z : ℂˣ} {phi : Value}

def count (D : MonomialData G I) (i : I) (g : G) : ℕ :=
  Fintype.card {j // D.flux i j = g}

structure Realization (D : MonomialData G I) {ω : Twist G}
    (z : ℂ) (X : I → TwistedDouble ω) (fusion : I → I → I → ℕ) : Prop where
  simple : ∀ i, Simple (X i)
  complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i)
  distinct : ∀ i j, (X i ≅ X j) → i = j
  dimension : ∀ i, FusionCategory.fpdim (X i) = D.dim i
  channels : ∀ i j k, Module.finrank ℂ (X i ⊗ X j ⟶ X k) = fusion i j k
  spin : ∀ i, rotation (X i) = eval z (D.T i) • 𝟙 _
  link : ∀ i j, trace (X i ⊗ X j) ((β_ (X j) (X i)).inv ≫ (β_ (X i) (X j)).inv) =
    eval z (D.S i j)

namespace Valid
variable (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

theorem realized [Fintype I] [LinearOrder I] (root : eval (z:ℂ) phi + (z:ℂ)^phi.length = 0)
    (pos : 0 < phi.length) (size : ∑ i, (D.dim i)^2 = Fintype.card G ^ 2)
    (fusion : I → I → I → ℕ) (hf : ∀ i j, i ≤ j → ∀ k,
      D.rank n i j k = fusion i j k ∧ fusion i j k = fusion j i k) :
    D.Realization z (h.X ζ) fusion where
  simple := h.simple ζ
  complete := complete_of_dimension _ (h.simple ζ) (h.distinct_obj ζ) (by
    change ∑ i, (Fintype.card (Fin (D.dim i)))^2 = _
    simpa using size)
  distinct := h.distinct_obj ζ
  dimension i := congrArg Nat.cast (Fintype.card_fin (D.dim i))
  channels i j k := by
    rcases le_total i j with e|e
    · exact (Valid.fusion i j k h ζ).trans (hf i j e k).1
    · exact (Linear.homCongr ℂ (β_ (h.X ζ i) (h.X ζ j)) (Iso.refl (h.X ζ k))).finrank_eq.trans
        ((Valid.fusion j i k h ζ).trans ((hf j i e k).1.trans (hf j i e k).2))
  spin := h.spin_eq ζ root pos
  link := h.link_eq ζ root pos

theorem electric (v : I → ℕ) (hv : ∀ i, D.count i 1 = v i) :
    ∀ i, Module.finrank ℂ (h.X ζ i ⟶ (Electric.algebra (h.twist ζ)).X) = v i := by
  intro i
  exact (Induction.homEquiv (h.X ζ i) (line _ 1)).finrank_eq.trans
    ((Electric.coords _ 1).finrank_eq.trans ((Module.finrank_pi _).trans (hv i)))

theorem boundary (branch : I → G → ℕ) (fusion : G → G → G → ℕ)
    (hb : ∀ i g, D.count i g = branch i g)
    (hf : ∀ g k l, (if g*k=l then 1 else 0) = fusion g k l) :
    Electric.Boundary (h.X ζ) branch fusion where
  model := Electric.model _
  branching i g := (Electric.branch_rank (h.X ζ i) g).trans (hb i g)
  product g k l := (Electric.line_fusion _ g k l).trans (hf g k l)

end Valid
end
end WeylLib.Cohomology.TwistedDouble.MonomialData
