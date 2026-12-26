import WeylLib.DoubleModulesComparison

/-! Naturality, associativity and the two unit triangles of the compression tensorator. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


namespace Corner
open Relative
variable {k : Endpoint} (P : Corner B k)

namespace Compatible
variable {P} (h : P.Compatible) {M N : B.Modules} (K : B.Modules)
include h

theorem right_action (x : P.space M) :
    Relative.right M x.val (e B) = x.val := by
  rw [e,right_basis]
  simp only [Subgroup.coe_one,source,inv_one,one_mul,M.X.data.identity _ (M.X.mem _)]
  exact h.acts M x

theorem map_left (f : M ⟶ N) (x : P.space M) (y : P.space K) :
    P.tensorator N K ((P.functor.map f).map x ⊗ₜ[ℂ] y) =
    (P.functor.map (f ▷ K)).map (P.tensorator M K (x ⊗ₜ[ℂ] y)) := by
  apply Subtype.ext
  change (P.tensorator N K _).val = lin (f ▷ K).hom (P.tensorator M K _).val
  erw [h.tensor_apply,h.tensor_apply]
  exact (congrArg (fun u => lin u (x.val ⊗ₜ[ℂ] y.val)) (B.A.quotient_right f K)).symm

theorem map_right (f : M ⟶ N) (x : P.space K) (y : P.space M) :
    P.tensorator K N (x ⊗ₜ[ℂ] (P.functor.map f).map y) =
    (P.functor.map (K ◁ f)).map (P.tensorator K M (x ⊗ₜ[ℂ] y)) := by
  apply Subtype.ext
  change (P.tensorator K N _).val = lin (K ◁ f).hom (P.tensorator K M _).val
  erw [h.tensor_apply,h.tensor_apply]
  exact (congrArg (fun u => lin u (x.val ⊗ₜ[ℂ] y.val)) (B.A.quotient_left K f)).symm

theorem associate (x : P.space M) (y : P.space N) (z : P.space K) :
    (P.functor.map (α_ M N K).hom).map
      (P.tensorator (M ⊗ N) K (P.tensorator M N (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)) =
    P.tensorator M (N ⊗ K) (x ⊗ₜ[ℂ] P.tensorator N K (y ⊗ₜ[ℂ] z)) := by
  apply Subtype.ext
  change lin (α_ M N K).hom.hom (P.tensorator (M ⊗ N) K _).val =
    (P.tensorator M (N ⊗ K) _).val
  erw [h.tensor_apply,h.tensor_apply,h.tensor_apply,h.tensor_apply]
  exact congrArg (fun u => lin u ((x.val ⊗ₜ[ℂ] y.val) ⊗ₜ[ℂ] z.val))
    (B.A.quotient_assoc M N K)

theorem left (c : ℂ) (x : P.space M) :
    c • x = (P.functor.map (λ_ M).hom).map
      (P.tensorator (U B) M (P.unitMap c ⊗ₜ[ℂ] x)) := by
  apply Subtype.ext
  change c • x.val = lin (λ_ M).hom.hom (P.tensorator (U B) M _).val
  have u : lin (λ_ M).hom.hom (q (U B) M (e B ⊗ₜ[ℂ] x.val)) = x.val :=
    (congrArg (fun f => lin f (e B ⊗ₜ[ℂ] x.val)) (B.A.quotient_leftUnit M)).trans (h.acts M x)
  erw [h.tensor_apply,h.unit_apply,TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul,map_smul,u]

theorem right_unit (c : ℂ) (x : P.space M) :
    c • x = (P.functor.map (ρ_ M).hom).map
      (P.tensorator M (U B) (x ⊗ₜ[ℂ] P.unitMap c)) := by
  apply Subtype.ext
  change c • x.val = lin (ρ_ M).hom.hom (P.tensorator M (U B) _).val
  have u : lin (ρ_ M).hom.hom (q M (U B) (x.val ⊗ₜ[ℂ] e B)) = x.val :=
    (congrArg (fun f => lin f (x.val ⊗ₜ[ℂ] e B)) (B.A.quotient_rightUnit M)).trans (h.right_action x)
  erw [h.tensor_apply,h.unit_apply,TensorProduct.tmul_smul,map_smul,map_smul,u]

def core : P.functor.CoreMonoidal where
  εIso := h.unitIso
  μIso := fun M N => h.tensorIso M N
  μIso_hom_natural_left f K := by
    apply Sector.Hom.ext
    apply TensorProduct.ext'
    exact h.map_left K f
  μIso_hom_natural_right K f := by
    apply Sector.Hom.ext
    apply TensorProduct.ext'
    exact h.map_right K f
  associativity M N K := by
    apply Sector.Hom.ext
    apply TensorProduct.ext_threefold
    exact h.associate K
  left_unitality M := by
    apply Sector.Hom.ext
    apply TensorProduct.ext'
    exact h.left
  right_unitality M := by
    apply Sector.Hom.ext
    apply TensorProduct.ext'
    exact fun x c => h.right_unit c x

end Compatible
end Corner
end
end WeylLib.Topo.DoubleRep.BoundaryData
