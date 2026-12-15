import WeylLib.DoubleCategory
import Mathlib.CategoryTheory.Monoidal.Rigid.Braided

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory DoubleModule
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable (X : DoubleRep G)

def asSpace : X ≅ ofSpace X.data :=
  (isoOfEquiv (X := ofSpace X.data) (Y := X) (LinearEquiv.ofBijective X.data.space.subtype
    ⟨Subtype.val_injective,fun x => ⟨⟨x,X.mem x⟩,rfl⟩⟩)
    ⟨fun _ _ => rfl,fun _ _ => rfl⟩).symm

def fromUnit {Y : DoubleRep G} (v : Y.carrier) (h : Y.data.Fixed v) : unit G ⟶ Y :=
  ⟨LinearMap.toSpanSingleton ℂ Y.carrier v, by
    constructor
    · intro a c
      change (if a = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) c • v =
        Y.data.grade a (c • v)
      have e := Y.data.orthogonal a 1 v h.1
      rw [h.2.1] at e
      rw [grade_scalar,map_smul,e]
      split <;> simp
    · intro t c
      change c • v = Y.data.act t (c • v)
      rw [map_smul,h.2.2]⟩

abbrev dualObj : DoubleRep G where
  carrier := Module.Dual ℂ X.data.space
  data := X.data.dual
  full := rfl

def coev : unit G ⟶ pair X.dualObj (ofSpace X.data) :=
  fromUnit X.data.cup X.data.cup_fixed

def ev : pair (ofSpace X.data) X.dualObj ⟶ unit G :=
  ⟨contractRight ℂ X.data.space, by
    constructor
    · intro g z
      let A := X.data
      change contractRight ℂ A.space (pairGrade A.onSpace A.dual g z) =
        (if g = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) (contractRight ℂ A.space z)
      refine pure_induction A.onSpace A.dual (fun u =>
        contractRight ℂ A.space (pairGrade A.onSpace A.dual g u) =
          (if g = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) (contractRight ℂ A.space u))
          ?_ ?_ ?_ ?_ z ((pair (ofSpace X.data) X.dualObj).mem z)
      · intro x hx f hf a b ha hb
        rw [pairGrade_apply _ _ hx hf ha hb,grade_scalar]
        by_cases h : a*b = 1
        · rw [h]; split <;> simp
        · have e := A.pairing_degree f x b a hb ha (by
            intro k
            exact h ((mul_eq_one_comm).mp k))
          split <;> simp [e]
      · simp
      · intro u v hu hv; rw [map_add,map_add,map_add,map_add,hu,hv]
      · intro c u hu; rw [map_smul,map_smul,map_smul,map_smul,hu]
    · intro t z
      change contractRight ℂ X.data.space
        (TensorProduct.map (X.data.onSpace.act t) (X.data.dual.act t) z) =
          contractRight ℂ X.data.space z
      change X.data.space ⊗[ℂ] Module.Dual ℂ X.data.space at z
      induction z using TensorProduct.inductionOn with
      | tmul x f => exact X.data.pairing_invariant f x t
      | add _ _ hu hv => rw [map_add,map_add,map_add,hu,hv]⟩

variable {V : Type} [AddCommGroup V] [Module ℂ V]
    (A : DoubleModule G V)

theorem eval_left (x : A.space) (w : Module.Dual ℂ A.space ⊗[ℂ] A.space) :
    TensorProduct.map (contractRight ℂ A.space) LinearMap.id
      ((TensorProduct.assoc ℂ A.space (Module.Dual ℂ A.space) A.space).symm (x ⊗ₜ[ℂ] w)) =
        (1 : ℂ) ⊗ₜ[ℂ] dualTensorHom ℂ A.space A.space w x := by
  induction w using TensorProduct.inductionOn with
  | tmul f y =>
    change f x ⊗ₜ[ℂ] y = (1 : ℂ) ⊗ₜ[ℂ] (f x • y)
    rw [← TensorProduct.smul_tmul,smul_eq_mul,mul_one]
  | add _ _ hu hv =>
    rw [TensorProduct.tmul_add,map_add,map_add,hu,hv,map_add,LinearMap.add_apply,TensorProduct.tmul_add]

theorem eval_right (f : Module.Dual ℂ A.space) (w : Module.Dual ℂ A.space ⊗[ℂ] A.space) :
    TensorProduct.map LinearMap.id (contractRight ℂ A.space)
      (TensorProduct.assoc ℂ (Module.Dual ℂ A.space) A.space (Module.Dual ℂ A.space)
        (w ⊗ₜ[ℂ] f)) = A.contractDual w f ⊗ₜ[ℂ] (1 : ℂ) := by
  induction w using TensorProduct.inductionOn with
  | tmul g y =>
    rw [contractDual_pure]
    change g ⊗ₜ[ℂ] f y = (f y • g) ⊗ₜ[ℂ] (1 : ℂ)
    rw [TensorProduct.smul_tmul,smul_eq_mul,mul_one]
  | add _ _ hu hv =>
    rw [TensorProduct.add_tmul,map_add,map_add,hu,hv,map_add,LinearMap.add_apply,TensorProduct.add_tmul]

@[instance_reducible] def exactDual : ExactPairing X.dualObj (ofSpace X.data) where
  coevaluation' := X.coev
  evaluation' := X.ev
  coevaluation_evaluation' := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro x c
    change ℂ at c
    change ↥X.data.space at x
    change TensorProduct.map (contractRight ℂ X.data.space) LinearMap.id
      ((TensorProduct.assoc ℂ X.data.space (Module.Dual ℂ X.data.space) X.data.space).symm
        (x ⊗ₜ[ℂ] (c • X.data.cup))) = (1 : ℂ) ⊗ₜ[ℂ] (c • x)
    rw [eval_left,map_smul,LinearMap.smul_apply,cup_cancel]
  evaluation_coevaluation' := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro c f
    change ℂ at c
    change Module.Dual ℂ X.data.space at f
    change TensorProduct.map LinearMap.id (contractRight ℂ X.data.space)
      (TensorProduct.assoc ℂ (Module.Dual ℂ X.data.space) X.data.space (Module.Dual ℂ X.data.space)
        ((c • X.data.cup) ⊗ₜ[ℂ] f)) = (c • f) ⊗ₜ[ℂ] (1 : ℂ)
    rw [eval_right,map_smul,LinearMap.smul_apply,cup_cancel_dual]

@[instance_reducible] def leftDual : HasLeftDual X where
  leftDual := X.dualObj
  exact := by
    letI := X.exactDual
    exact exactPairingCongrRight X.asSpace

instance : RigidCategory (DoubleRep G) := by
  letI : LeftRigidCategory (DoubleRep G) := { leftDual := leftDual }
  exact BraidedCategory.rigidCategoryOfLeftRigidCategory

end
end WeylLib.Topo.DoubleRep
