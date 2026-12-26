import WeylLib.DoubleModulesHeckeTensor

/-! The associator of the balanced product rebrackets elementary tensors,
and the unitors are the two twisted subgroup actions. -/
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
variable {M N : B.Modules} (K : B.Modules)

theorem compressed_right (f : M ⟶ N) (x : (restrict M).X.V) (y : (restrict K).X.V) :
    ((functor B).map (f ▷ K)).map (compressed M K (x ⊗ₜ[ℂ] y)) =
      compressed N K (((functor B).map f).map x ⊗ₜ[ℂ] y) := by
  apply Subtype.ext
  change lin (f ▷ K).hom (B.electric.tensorator M K _).val =
     (B.electric.tensorator N K _).val
  erw [compressed_val,compressed_val]
  exact congrArg (fun u => lin u ((x : B.electric.space M).val ⊗ₜ[ℂ]
    (y : B.electric.space K).val)) (B.A.quotient_right f K)

theorem compressed_left (f : M ⟶ N) (x : (restrict K).X.V) (y : (restrict M).X.V) :
    ((functor B).map (K ◁ f)).map (compressed K M (x ⊗ₜ[ℂ] y)) =
      compressed K N (x ⊗ₜ[ℂ] ((functor B).map f).map y) := by
  apply Subtype.ext
  change lin (K ◁ f).hom (B.electric.tensorator K M _).val =
     (B.electric.tensorator K N _).val
  erw [compressed_val,compressed_val]
  exact congrArg (fun u => lin u ((x : B.electric.space K).val ⊗ₜ[ℂ]
    (y : B.electric.space M).val)) (B.A.quotient_left K f)

theorem compressed_assoc (x : (restrict M).X.V) (y : (restrict N).X.V) (z : (restrict K).X.V) :
    ((functor B).map (α_ M N K).hom).map
      (compressed (M ⊗ N) K (compressed M N (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)) =
    compressed M (N ⊗ K) (x ⊗ₜ[ℂ] compressed N K (y ⊗ₜ[ℂ] z)) := by
  apply Subtype.ext
  change B.electric.space M at x
  change B.electric.space N at y
  change B.electric.space K at z
  change lin (α_ M N K).hom.hom
    (B.electric.tensorator (M ⊗ N) K (B.electric.tensorator M N (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)).val =
    (B.electric.tensorator M (N ⊗ K) (x ⊗ₜ[ℂ] B.electric.tensorator N K (y ⊗ₜ[ℂ] z))).val
  erw [compressed_val,compressed_val,compressed_val,compressed_val]
  exact congrArg (fun u => lin u ((x.val ⊗ₜ[ℂ] y.val) ⊗ₜ[ℂ] z.val)) (B.A.quotient_assoc M N K)

abbrev raise (K : B.Modules) := ((equivalence B).unitIso.app K).hom
abbrev lower (K : B.Modules) := ((equivalence B).unitIso.app K).inv

theorem raise_lower (x : (restrict K).X.V) :
    ((functor B).map (lower K)).map (((functor B).map (raise K)).map x) = x := by
  have h : (functor B).map (raise K) ≫ (functor B).map (lower K) = 𝟙 _ := by
    rw [← Functor.map_comp,raise,lower,Iso.hom_inv_id,CategoryTheory.Functor.map_id]
  exact congrArg (fun f : restrict K ⟶ restrict K => f.map x) h

theorem identify_raise :
    (restrict K).identify.inv = (functor B).map (raise K) :=
  (equivalence B).counitInv_app_functor K

theorem lift_right (x : (restrict M).X.V) (y : (restrict K).X.V) :
    ((functor B).map (lower M ▷ K)).map (compressed (restrict M).model K
      ((restrict M).identify.inv.map x ⊗ₜ[ℂ] y)) = compressed M K (x ⊗ₜ[ℂ] y) := by
  erw [compressed_right,identify_raise,raise_lower]
  rfl

theorem lift_left (x : (restrict K).X.V) (y : (restrict M).X.V) :
    ((functor B).map (K ◁ lower M)).map (compressed K (restrict M).model
      (x ⊗ₜ[ℂ] (restrict M).identify.inv.map y)) = compressed K M (x ⊗ₜ[ℂ] y) := by
  erw [compressed_left,identify_raise,raise_lower]
  rfl

theorem π_assoc (Z : Hecke B) (x : X.X.V) (y : Y.X.V) (z : Z.X.V) :
    (α_ X Y Z).hom.map ((X ⊗ Y).π Z (X.π Y (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)) =
      X.π (Y ⊗ Z) (x ⊗ₜ[ℂ] Y.π Z (y ⊗ₜ[ℂ] z)) := by
  let u := X.identify.inv.map x
  let v := Y.identify.inv.map y
  let w := Z.identify.inv.map z
  let M := X.model
  let N := Y.model
  let K := Z.model
  have e := lift_right K (M := M ⊗ N) (compressed M N (u ⊗ₜ[ℂ] v)) w
  have a := compressed_assoc K (M := M) (N := N) u v w
  have f := compressed_left M (raise (N ⊗ K)) u (compressed N K (v ⊗ₜ[ℂ] w))
  have g := congrArg (fun k : restrict (N ⊗ K) ⟶ restrict (restrict (N ⊗ K)).model =>
    compressed M (restrict (N ⊗ K)).model (u ⊗ₜ[ℂ] k.map (compressed N K (v ⊗ₜ[ℂ] w))))
    (identify_raise (N ⊗ K)).symm
  exact (congrArg ((functor B).map (M ◁ raise (N ⊗ K))).map
    ((congrArg ((functor B).map (α_ M N K).hom).map e).trans a)).trans (f.trans g)

def generator (h : B.H) : (𝟙_ (Hecke B)).X.V :=
  (⟨B.basis h 1,by
    change lin μ[B.A.X] (B.basis 1 1 ⊗ₜ[ℂ] B.basis h 1) = B.basis h 1
    erw [B.product,B.normalized,Units.val_one,one_smul,one_mul]⟩ : B.electric.space (U B))

theorem π_leftUnit (h : B.H) (x : X.X.V) :
    (λ_ X).hom.map ((𝟙_ (Hecke B)).π X (generator h ⊗ₜ[ℂ] x)) = X.left h x := by
  let M := X.model
  have e : ((functor B).map (λ_ M).hom).map
      (compressed (U B) M (generator h ⊗ₜ[ℂ] X.identify.inv.map x)) =
        (restrict M).left h (X.identify.inv.map x) := by
    apply Subtype.ext
    change lin (λ_ M).hom.hom (B.electric.tensorator (U B) M _).val = _
    erw [compressed_val]
    exact congrArg (fun f => lin f (B.basis h 1 ⊗ₜ[ℂ]
      (X.identify.inv.map x : B.electric.space M).val)) (B.A.quotient_leftUnit M)
  have f := lift_right M (M := U B) (generator h) (X.identify.inv.map x)
  have g : X.identify.hom.map ((restrict M).left h (X.identify.inv.map x)) = X.left h x := by
    unfold left
    erw [X.identify.hom.rho,cancel_in]
  exact (congrArg X.identify.hom.map ((congrArg ((functor B).map (λ_ M).hom).map f).trans e)).trans g

theorem π_rightUnit (h : B.H) (x : X.X.V) :
    (ρ_ X).hom.map (X.π (𝟙_ (Hecke B)) (x ⊗ₜ[ℂ] generator h)) = X.right h x := by
  let M := X.model
  have e : ((functor B).map (ρ_ M).hom).map
      (compressed M (U B) (X.identify.inv.map x ⊗ₜ[ℂ] generator h)) =
        (restrict M).right h (X.identify.inv.map x) := by
    apply Subtype.ext
    change lin (ρ_ M).hom.hom (B.electric.tensorator M (U B) _).val = _
    erw [compressed_val,right_val]
    exact congrArg (fun f => lin f ((X.identify.inv.map x : B.electric.space M).val
      ⊗ₜ[ℂ] B.basis h 1)) (B.A.quotient_rightUnit M)
  have f := lift_left M (M := U B) (X.identify.inv.map x) (generator h)
  have g : X.identify.hom.map ((restrict M).right h (X.identify.inv.map x)) = X.right h x := by
    erw [map_right,cancel_in]
  exact (congrArg X.identify.hom.map ((congrArg ((functor B).map (ρ_ M).hom).map f).trans e)).trans g

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
