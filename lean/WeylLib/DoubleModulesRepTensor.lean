import WeylLib.DoubleModulesNeutral
import WeylLib.DoubleModulesHecke
import WeylLib.DoubleModulesRep

/-! At H = G, the residual action on neutral components of the relative
tensor product is the diagonal action of G. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


open Relative Corner
namespace Magnetic
variable (all : ∀ g : G, g ∈ B.H) (M N : B.Modules)

include all in
theorem block_span (x : B.H) (t : G) :
    ∃ z : ℂ, B.magnetic.proj (U B) (B.basis x t) = z • e B := by
  change ∃ z : ℂ, B.A.X.data.grade 1 (B.basis x t) = z • e B
  rw [B.grade]
  split
  · next h =>
    have one : x = 1 := Subtype.ext (by
      unfold source at h
      rw [mul_eq_one_iff_eq_inv,inv_mul_eq_iff_eq_mul,mul_inv_cancel] at h
      exact h)
    subst x
    exact ⟨1,(Hecke.stable (B := B) ⟨t,all t⟩).trans (one_smul ℂ _).symm⟩
  · exact ⟨0,(zero_smul ℂ (e B)).symm⟩

include all in
theorem compatible : B.magnetic.Compatible where
  unit := by
    change B.A.X.data.grade 1 (B.basis 1 1) = B.basis 1 1
    rw [B.grade,ite_eq_left (by simp [source])]
  span := block_span all
  scalar a := by
    change B.A.X.data.act a (B.basis 1 1) = (1 : ℂ) • e B
    erw [B.act,one_mul,one_smul]
    exact Hecke.stable (B := B) ⟨a,all a⟩
  acts M x := shift_one all M x.val
  closed M N x y := by
    rw [grade_one M N x.val y.val y.property,show M.X.data.grade 1 x.val = _ from x.property]
  equivariant M N a x y := (Relative.act M N a x.val y.val).symm
  injective := Magnetic.injective all
  range := quotient_range all

@[instance_reducible] def strong : (equivalence all).functor.Monoidal :=
  (compatible all).core.toMonoidal

end Magnetic
end
end WeylLib.Topo.DoubleRep.BoundaryData
