import WeylLib.PointedRealization
import WeylLib.PointedTransport

/-! The subgroup algebra as a connected separable commutative object
in the Drinfeld center itself. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
open scoped MonObj
noncomputable section
set_option maxHeartbeats 1200000
variable {q : ℕ} [NeZero q] {I : Type}

namespace Realize

def hom (X Y : Bulk q) : (X ⟶ Y) ≃ₗ[ℂ] (obj X ⟶ obj Y) where
  toFun := (functor q).map
  invFun f := ⟨f.f.mat, (intertwines X Y f.f).mp ((TwistedDouble.commute _ _ _).mp f.comm)⟩
  left_inv _ := rfl
  right_inv _ := rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

end Realize

namespace GroupAlgebra
open Realize
variable (H : Subgroup (Lattice q)) [Fintype H] [DecidableEq H]

abbrev center := obj (carrier H)

def centralUnit : 𝟙_ (Z q) ⟶ center H where
  f := ((functor q).map (unit H)).f
  comm := (TwistedDouble.commute (𝟙_ (Z q)) (center H) ((functor q).map (unit H)).f).mpr (by
    intro g
    erw [unit_act (q := q) g]
    exact (TwistedDouble.commute _ _ _).mp ((functor q).map (unit H)).comm g)

def centralProduct : center H ⊗ center H ⟶ center H where
  f := ((functor q).map (product H)).f
  comm := (TwistedDouble.commute (center H ⊗ center H) (center H) ((functor q).map (product H)).f).mpr (by
    intro g
    erw [prod_act (carrier H) (carrier H) g]
    exact (TwistedDouble.commute _ _ _).mp ((functor q).map (product H)).comm g)

def centralSection : center H ⟶ center H ⊗ center H where
  f := ((functor q).map (splitMul H)).f
  comm := (TwistedDouble.commute (center H) (center H ⊗ center H) ((functor q).map (splitMul H)).f).mpr (by
    intro g
    erw [prod_act (carrier H) (carrier H) g]
    exact (TwistedDouble.commute _ _ _).mp ((functor q).map (splitMul H)).comm g)

private theorem entries {X Y : Bulk q} {f g : X ⟶ Y} (h : f = g) (i : X.I) (j : Y.I) :
    f.mat i j = g.mat i j := congrArg (fun m : X ⟶ Y => m.mat i j) h

instance mon : MonObj (center H) where
  one := centralUnit H
  mul := centralProduct H
  one_mul := Center.ext _ _ (Map.ext (fun i j => by exact entries (MonObj.one_mul (X := carrier H)) i j))
  mul_one := Center.ext _ _ (Map.ext (fun i j => by exact entries (MonObj.mul_one (X := carrier H)) i j))
  mul_assoc := Center.ext _ _ (Map.ext (fun i j => by exact entries (MonObj.mul_assoc (X := carrier H)) i j))

theorem multiplicity (a : Lattice q) [Decidable (a ∈ H)] :
    Module.finrank ℂ (obj (line a) ⟶ center H) = if a ∈ H then 1 else 0 := by
  rw [← (hom (line a) (carrier H)).finrank_eq]
  by_cases h : a ∈ H
  · let E : (line a ⟶ carrier H) ≃ₗ[ℂ] ℂ :=
      { toFun := fun f => f.mat () ⟨a,h⟩
        invFun := fun z => {
          mat := fun _ b => if (⟨a,h⟩:H) = b then z else 0
          preserves := by
            intro _ b n
            split at n
            · next e => exact congrArg Subtype.val e
            · contradiction }
        left_inv := by
          intro f
          apply Map.ext
          rintro ⟨⟩ b
          change (if (⟨a,h⟩:H) = b then f.mat () ⟨a,h⟩ else 0) = f.mat () b
          split
          · next e => rw [e]
          · next e => exact (not_not.mp (fun n => e (Subtype.ext (f.preserves () b n)))).symm
        right_inv := fun z => ite_eq_left rfl
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    rw [E.finrank_eq,Module.finrank_self,ite_eq_left h]
  · have z (f : line a ⟶ carrier H) : f = 0 := by
      apply Map.ext
      intro i b
      have e : a ≠ (b:H).val := fun t => h (t.symm ▸ b.property)
      exact not_not.mp (fun n => e (f.preserves i b n))
    let : Subsingleton (line a ⟶ carrier H) := ⟨fun f k => (z f).trans (z k).symm⟩
    rw [ite_eq_right h]
    exact Module.finrank_zero_of_subsingleton

def lagrangian (iso : ∀ h k : H, (double q).r h k = 1) (size : Fintype.card H = q) :
    Topo.LagrangianAlgebra (Z q) := by
  classical
  letI : IsCommMonObj (center H) :=
    ⟨Center.ext _ _ (Map.ext (fun i j => by exact entries (commutative H (double q) iso) i j))⟩
  exact {
    X := center H
    connected := by
      rw [(Linear.homCongr ℂ (unitIso (q := q)) (Iso.refl (center H))).finrank_eq]
      exact (multiplicity H 1).trans (ite_eq_left H.one_mem)
    splitMul := centralSection H
    split_id := Center.ext _ _ (Map.ext (fun i j => by exact entries (split_id H) i j))
    linear_left := by
      apply Center.ext
      simp only [Center.comp_f,Center.whiskerLeft_f,Center.associator_inv_f,Center.whiskerRight_f]
      exact Map.ext (entries (linear_left H))
    linear_right := Center.ext _ _ (Map.ext (fun i j => by exact entries (linear_right H) i j))
    maximal := by
      rw [TwistedDouble.global_dimension]
      change (Fintype.card H:ℝ)^2 = (Fintype.card (Cyclic q):ℝ)^2
      rw [size,Fintype.card_congr (Multiplicative.toAdd (α := ZMod q)),ZMod.card] }

end GroupAlgebra

open scoped Classical
variable {C : Chart q I} {v : I → ℕ} (S : C.Support v)

def Chart.Support.algebra (S : C.Support v) : Topo.LagrangianAlgebra (Z q) :=
  GroupAlgebra.lagrangian S.subgroup
    (fun h k => S.trivial_braid _ _ h.property k.property)
    ((Fintype.card_congr S.elements.symm).trans (Fintype.card_fin _))

theorem condensation :
    ∀ i, Module.finrank ℂ ((charge (C.c i)).obj ⟶ S.algebra.X) = v i := by
  intro i
  refine (GroupAlgebra.multiplicity S.subgroup (C.c i)).trans ?_
  rw [S.mem]
  have := S.bound i
  split <;> omega

end
end WeylLib.Pointed
