import WeylLib.DoubleModulesHeckeBalance

/-! The transported tensor product has the universal property of the
relative tensor over the twisted subgroup algebra. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


open Relative Corner
namespace Hecke
variable (X Y : Hecke B)

instance : MonoidalCategory (Hecke B) := Monoidal.transport (equivalence B)

@[instance_reducible] def strong (B : BoundaryData G) : (equivalence B).functor.Monoidal :=
  inferInstanceAs (Monoidal.equivalenceTransported (equivalence B)).functor.Monoidal

abbrev model := (equivalence B).inverse.obj X

abbrev identify : restrict X.model ≅ X := (equivalence B).counitIso.app X

theorem map_right {X Y : Hecke B} (f : X ⟶ Y) (h : B.H) (x : X.X.V) :
    f.map (X.right h x) = Y.right h (f.map x) := by
  unfold right left
  rw [LinearMap.comp_apply,LinearMap.comp_apply,f.rho,f.act]

def π : X.X.V ⊗[ℂ] Y.X.V →ₗ[ℂ] (X ⊗ Y).X.V :=
  (compressed X.model Y.model).comp (TensorProduct.map X.identify.inv.map Y.identify.inv.map)

theorem π_apply (x : X.X.V) (y : Y.X.V) :
    X.π Y (x ⊗ₜ[ℂ] y) = compressed X.model Y.model
      (X.identify.inv.map x ⊗ₜ[ℂ] Y.identify.inv.map y) := rfl

theorem π_grade (a : G) (x : X.X.V) (y : Y.X.V) :
    (X ⊗ Y).X.op a (X.π Y (x ⊗ₜ[ℂ] y)) =
    ∑ b, X.π Y (X.X.op b x ⊗ₜ[ℂ] Y.X.op (b⁻¹*a) y) := by
  have h (M N : B.Modules) (u : B.electric.space M) (v : B.electric.space N) :
      (restrict (M ⊗ N)).X.op a (compressed M N (u ⊗ₜ[ℂ] v)) =
      ∑ b, compressed M N ((restrict M).X.op b u ⊗ₜ[ℂ] (restrict N).X.op (b⁻¹*a) v) := by
    apply Subtype.ext
    change (M ⊗ N).X.data.grade a (B.electric.tensorator M N _).val = _
    erw [compressed_val,Relative.grade,Submodule.coe_sum]
    apply Finset.sum_congr rfl
    intro b _
    exact (compressed_val M N (B.electric.restrict M b u)
      (B.electric.restrict N (b⁻¹*a) v)).symm
  simp only [π_apply,X.identify.inv.grade,Y.identify.inv.grade]
  exact h X.model Y.model _ _

theorem π_act (a : B.H) (x : X.X.V) (y : Y.X.V) :
    (X ⊗ Y).act a (X.π Y (x ⊗ₜ[ℂ] y)) = X.π Y (X.act a x ⊗ₜ[ℂ] Y.act a y) := by
  rw [π_apply,π_apply,X.identify.inv.act,Y.identify.inv.act]
  apply Subtype.ext
  change (X.model ⊗ Y.model).X.data.act a.val (B.electric.tensorator X.model Y.model _).val =
    (B.electric.tensorator X.model Y.model _).val
  erw [compressed_val,compressed_val,Relative.act]
  rfl

theorem π_left (a : B.H) (x : X.X.V) (y : Y.X.V) :
    (X ⊗ Y).left a (X.π Y (x ⊗ₜ[ℂ] y)) = X.π Y (X.left a x ⊗ₜ[ℂ] y) := by
  rw [π_apply,π_apply,left,left,X.identify.inv.rho]
  apply Subtype.ext
  change operation (X.model ⊗ Y.model) (B.basis a 1)
    (B.electric.tensorator X.model Y.model _).val = (B.electric.tensorator X.model Y.model _).val
  erw [compressed_val,compressed_val,Relative.linear]
  rfl

theorem π_balanced : Balanced X Y (X.π Y) := by
  intro h x y
  rw [π_apply,π_apply,map_right,left,Y.identify.inv.rho]
  exact compressed_balanced X.model Y.model h _ _

theorem cancel_in (x : X.X.V) : X.identify.hom.map (X.identify.inv.map x) = x :=
  congrArg (fun f : X ⟶ X => f.map x) X.identify.inv_hom_id

theorem cancel_out (x : (restrict X.model).X.V) :
    X.identify.inv.map (X.identify.hom.map x) = x :=
  congrArg (fun f : restrict X.model ⟶ restrict X.model => f.map x)
    X.identify.hom_inv_id

theorem π_onto : Function.Surjective (X.π Y) := by
  intro z
  obtain ⟨t,rfl⟩ := compressed_onto X.model Y.model z
  have e : (X.π Y).comp (TensorProduct.map X.identify.hom.map Y.identify.hom.map) =
      compressed X.model Y.model := by
    apply TensorProduct.ext'
    intro x y
    rw [LinearMap.comp_apply,TensorProduct.map_tmul,π_apply,cancel_out,cancel_out]
    rfl
  exact ⟨_, LinearMap.congr_fun e t⟩

theorem universal {W : Type} [AddCommGroup W] [Module ℂ W]
    (f : X.X.V ⊗[ℂ] Y.X.V →ₗ[ℂ] W) (h : Balanced X Y f) :
    ∃! g : (X ⊗ Y).X.V →ₗ[ℂ] W, g.comp (X.π Y) = f := by
  let l := f.comp (TensorProduct.map X.identify.hom.map Y.identify.hom.map)
  obtain ⟨g,hg⟩ := compressed_factor X.model Y.model l (by
    intro a v w
    unfold l
    rw [LinearMap.comp_apply,LinearMap.comp_apply,TensorProduct.map_tmul,
      TensorProduct.map_tmul,map_right,left,Y.identify.hom.rho]
    exact h a _ _)
  have e : g.comp (X.π Y) = f := by
    apply TensorProduct.ext'
    intro x y
    have e := LinearMap.congr_fun hg (X.identify.inv.map x ⊗ₜ[ℂ] Y.identify.inv.map y)
    refine e.trans ?_
    unfold l
    rw [LinearMap.comp_apply,TensorProduct.map_tmul,cancel_in,cancel_in]
  refine ⟨g,e,?_⟩
  intro u hu
  apply LinearMap.ext
  intro z
  obtain ⟨t,rfl⟩ := X.π_onto Y z
  exact LinearMap.congr_fun (hu.trans e.symm) t

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
