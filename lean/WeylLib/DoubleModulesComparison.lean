import WeylLib.DoubleModulesRelative
import WeylLib.DoubleModulesSectors

/-! Criteria for a compression functor to preserve tensor products.
The tensorator is always the canonical balanced quotient restricted to
the chosen summands, and its unit is the identity block idempotent. -/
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

abbrev U (B : BoundaryData G) : B.Modules := 𝟙_ B.Modules
abbrev e (B : BoundaryData G) := B.basis 1 1

theorem coeff : (e B).val 1 1 = 1 := by
  have h := channel_entry B.H B.ω B.cocycle 1 1 1
  rw [ite_eq_left rfl,B.normalized,Units.val_one] at h
  exact h

def unitMap : ℂ →ₗ[ℂ] P.space (U B) :=
  (P.cut (U B)).comp (LinearMap.toSpanSingleton ℂ B.V (e B))

variable (M N : B.Modules)

def compare : P.space M ⊗[ℂ] P.space N →ₗ[ℂ] (M ⊗ N).X.carrier :=
  (q M N).comp (TensorProduct.map (P.space M).subtype (P.space N).subtype)

theorem compare_apply (x : P.space M) (y : P.space N) :
    P.compare M N (x ⊗ₜ[ℂ] y) = q M N (x.val ⊗ₜ[ℂ] y.val) := rfl

def tensorator : P.space M ⊗[ℂ] P.space N →ₗ[ℂ] P.space (M ⊗ N) :=
  (P.cut (M ⊗ N)).comp (P.compare M N)

/-- A concrete list of properties expressed before taking the quotient. -/
structure Compatible : Prop where
  unit : P.proj (U B) (e B) = e B
  span : ∀ x t, ∃ z : ℂ, P.proj (U B) (B.basis x t) = z • e B
  scalar : ∀ a, P.op (U B) a (e B) = Sector.unitOp k a 1 • e B
  acts : ∀ (M : B.Modules) (v : P.space M), operation M (e B) v.val = v.val
  closed : ∀ (M N : B.Modules) (x : P.space M) (y : P.space N),
    P.proj (M ⊗ N) (q M N (x.val ⊗ₜ[ℂ] y.val)) = q M N (x.val ⊗ₜ[ℂ] y.val)
  equivariant : ∀ (M N : B.Modules) a (x : P.space M) (y : P.space N),
    P.compare M N (Sector.tensorOp k (P.restrict M) (P.restrict N) a (x ⊗ₜ[ℂ] y)) =
    P.op (M ⊗ N) a (q M N (x.val ⊗ₜ[ℂ] y.val))
  injective : ∀ M N, Function.Injective (P.compare M N)
  range : ∀ (M N : B.Modules) (x : M.X.carrier) (y : N.X.carrier),
    P.proj (M ⊗ N) (q M N (x ⊗ₜ[ℂ] y)) ∈ LinearMap.range (P.compare M N)

namespace Compatible
variable {P} (h : P.Compatible)
include h

theorem unit_apply (z : ℂ) : (P.unitMap z).val = z • e B := by
  change P.proj (U B) (z • e B) = _
  erw [map_smul,h.unit]
  rfl

theorem bijective_unit : Function.Bijective P.unitMap := by
  let read : B.V →ₗ[ℂ] ℂ := {
    toFun v := v.val 1 1
    map_add' _ _ := rfl
    map_smul' _ _ := rfl }
  have u : read (e B) = 1 := coeff
  have eval (z : ℂ) : read (P.unitMap z).val = z := by
    erw [h.unit_apply,map_smul,u,smul_eq_mul,mul_one]
  have l : (LinearMap.toSpanSingleton ℂ B.V (e B)).comp (read.comp (P.proj (U B))) =
      P.proj (U B) := by
    apply B.ext
    intro x t
    change read (P.proj (U B) (B.basis x t)) • e B = _
    obtain ⟨z,hz⟩ := h.span x t
    erw [hz,map_smul,u,smul_eq_mul,mul_one]
  constructor
  · intro a b eq
    rw [← eval a,eq,eval]
  · intro v
    refine ⟨read v.val,Subtype.ext ?_⟩
    erw [h.unit_apply]
    have m := LinearMap.congr_fun l v.val
    change read (P.proj (U B) v.val) • e B = _ at m
    rw [P.fixed] at m
    exact m.trans (P.fixed _ v)

def unitIso : 𝟙_ (Sector k G) ≅ P.functor.obj (𝟙_ B.Modules) :=
  Sector.iso (LinearEquiv.ofBijective P.unitMap h.bijective_unit) (by
    intro a z
    apply Subtype.ext
    change ℂ at z
    change (P.unitMap (Sector.unitOp k a z)).val =
      P.op (U B) a (P.unitMap z).val
    have t : Sector.unitOp k a z = z • Sector.unitOp k a 1 := by
      rw [← map_smul,smul_eq_mul,mul_one]
    erw [h.unit_apply,h.unit_apply,map_smul,h.scalar,t,smul_assoc]
    rfl)

theorem tensor_apply (x : P.space M) (y : P.space N) :
    (P.tensorator M N (x ⊗ₜ[ℂ] y)).val = q M N (x.val ⊗ₜ[ℂ] y.val) :=
  h.closed M N x y

theorem val_tensor (t : P.space M ⊗[ℂ] P.space N) :
    (P.tensorator M N t).val = P.compare M N t := by
  have l : (P.space (M ⊗ N)).subtype.comp (P.tensorator M N) = P.compare M N :=
    TensorProduct.ext' (h.tensor_apply M N)
  exact LinearMap.congr_fun l t

theorem bijective_tensor : Function.Bijective (P.tensorator M N) := by
  constructor
  · intro x y eq
    apply h.injective
    rw [← h.val_tensor,eq,h.val_tensor]
  · intro z
    obtain ⟨t,ht⟩ := onto M N z.val
    have mem : P.proj (M ⊗ N) (q M N t) ∈ LinearMap.range (P.compare M N) := by
      clear ht
      induction t using TensorProduct.inductionOn with
      | tmul x y => exact h.range M N x y
      | add u v hu hv =>
        rw [map_add,map_add]
        exact Submodule.add_mem _ hu hv
    rw [ht,P.fixed] at mem
    obtain ⟨v,hv⟩ := mem
    exact ⟨v,Subtype.ext ((h.val_tensor M N v).trans hv)⟩

def tensorIso : P.functor.obj M ⊗ P.functor.obj N ≅ P.functor.obj (M ⊗ N) :=
  Sector.iso (LinearEquiv.ofBijective (P.tensorator M N) (h.bijective_tensor M N))
    (Sector.intertwine (X := P.functor.obj M) (Y := P.functor.obj N)
      (T := P.functor.obj (M ⊗ N)) _ (by
        intro a x y
        apply Subtype.ext
        change (P.tensorator M N _).val = P.op (M ⊗ N) a (P.tensorator M N _).val
        erw [h.val_tensor,h.tensor_apply]
        exact h.equivariant M N a x y))

end Compatible
end Corner
end
end WeylLib.Topo.DoubleRep.BoundaryData
