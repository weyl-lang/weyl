import WeylLib.DoubleBraiding
import Mathlib.LinearAlgebra.Contraction

namespace WeylLib.Topo.DoubleModule

open WeylLib.Ribbon.Loop
open scoped TensorProduct

universe w
variable {G V : Type w} [Group G] [Fintype G] [DecidableEq G]
  [AddCommGroup V] [Module ℂ V] (A : DoubleModule G V)

noncomputable def onSpace : DoubleModule G A.space where
  space := ⊤
  grade a := (A.grade a).restrict (A.grade_mem a)
  act t := (A.act t).restrict (A.act_mem t)
  grade_mem := by simp
  act_mem := by simp
  total x _ := by
    apply Subtype.ext
    rw [Submodule.coe_sum]
    exact A.total _ x.property
  orthogonal a b x _ := by
    apply Subtype.ext
    split
    · next e => exact (A.orthogonal a b _ x.property).trans (ite_eq_left e)
    · next e => exact (A.orthogonal a b _ x.property).trans (ite_eq_right e)
  identity x _ := Subtype.ext (A.identity _ x.property)
  product s t x _ := Subtype.ext (A.product s t _ x.property)
  covariance a t x _ := Subtype.ext (A.covariance a t _ x.property)

noncomputable def dual : DoubleModule G (Module.Dual ℂ A.space) where
  space := ⊤
  grade a := (A.onSpace.grade a⁻¹).dualMap
  act t := (A.onSpace.act t⁻¹).dualMap
  grade_mem := by simp
  act_mem := by simp
  total f _ := by
    ext x
    simp only [LinearMap.sum_apply,LinearMap.dualMap_apply,← map_sum]
    have e : ∑ a : G, A.onSpace.grade a⁻¹ x = x :=
      (Equiv.sum_comp (Equiv.inv G) (fun a => A.onSpace.grade a x)).trans
        (A.onSpace.total x Submodule.mem_top)
    rw [e]
  orthogonal a b f _ := by
    ext x
    simp only [LinearMap.dualMap_apply,A.onSpace.orthogonal _ _ x Submodule.mem_top,inv_inj]
    by_cases e : a = b
    · subst b; simp
    · simp [e,Ne.symm e]
  identity f _ := by
    ext x
    rw [LinearMap.dualMap_apply,inv_one,A.onSpace.identity _ Submodule.mem_top]
  product s t f _ := by
    ext x
    simp only [LinearMap.dualMap_apply,mul_inv_rev,A.onSpace.product _ _ x Submodule.mem_top]
  covariance a t f _ := by
    ext x
    simp only [LinearMap.dualMap_apply]
    have e := A.onSpace.covariance (source a t)⁻¹ t⁻¹ x Submodule.mem_top
    rw [show source (source a t)⁻¹ t⁻¹ = a⁻¹ by simp [source,mul_assoc]] at e
    rw [e]

theorem pairing_invariant (f : Module.Dual ℂ A.space) (x : A.space) (t : G) :
    A.dual.act t f (A.onSpace.act t x) = f x := by
  change f (A.onSpace.act t⁻¹ (A.onSpace.act t x)) = f x
  rw [A.onSpace.product _ _ x Submodule.mem_top,mul_inv_cancel,A.onSpace.identity x Submodule.mem_top]

theorem pairing_degree (f : Module.Dual ℂ A.space) (x : A.space) (a b : G)
    (hf : A.dual.grade a f = f) (hx : A.onSpace.grade b x = x) (ne : a*b ≠ 1) : f x = 0 := by
  have h : a⁻¹ ≠ b := by intro e; apply ne; rw [← e,mul_inv_cancel]
  have eq := A.onSpace.orthogonal a⁻¹ b x Submodule.mem_top
  rw [hx,ite_eq_right h] at eq
  rw [← hf]
  change f (A.onSpace.grade a⁻¹ x) = _
  rw [eq,map_zero]

theorem dual_twist (f : Module.Dual ℂ A.space) (x : A.space) :
    twist A.dual f x = f (twist A.onSpace x) := by
  simp only [twist,LinearMap.sum_apply,LinearMap.comp_apply,map_sum]
  conv => lhs; rw [← Equiv.sum_comp (Equiv.inv G)]
  apply Finset.sum_congr rfl
  intro a _
  change f (A.onSpace.grade (a⁻¹)⁻¹ (A.onSpace.act (a⁻¹)⁻¹ x)) = _
  have e := A.onSpace.covariance a a x Submodule.mem_top
  rw [show source a a = a by simp [source]] at e
  rw [inv_inv,e]

variable [FiniteDimensional ℂ V]

noncomputable def cup : Module.Dual ℂ A.space ⊗[ℂ] A.space :=
  (dualTensorHomEquiv ℂ A.space A.space).symm LinearMap.id

theorem cup_cancel (x : A.space) : dualTensorHom ℂ A.space A.space A.cup x = x := by
  simp [cup]

omit [FiniteDimensional ℂ V] in
theorem transport_contract (p q : Module.End ℂ A.space)
    (z : Module.Dual ℂ A.space ⊗[ℂ] A.space) (x : A.space) :
    dualTensorHom ℂ A.space A.space (TensorProduct.map p.dualMap q z) x =
      q (dualTensorHom ℂ A.space A.space z (p x)) := by
  induction z using TensorProduct.inductionOn with
  | tmul f y => simp [LinearMap.dualMap_apply]
  | add u v hu hv => simp [hu,hv]

theorem cup_invariant (t : G) :
    TensorProduct.map (A.dual.act t) (A.onSpace.act t) A.cup = A.cup := by
  apply (dualTensorHomEquiv ℂ A.space A.space).injective
  apply LinearMap.ext
  intro x
  change dualTensorHom ℂ A.space A.space
    (TensorProduct.map (A.onSpace.act t⁻¹).dualMap (A.onSpace.act t) A.cup) x =
      dualTensorHom ℂ A.space A.space A.cup x
  rw [A.transport_contract,A.cup_cancel,A.cup_cancel,
    A.onSpace.product _ _ x Submodule.mem_top,inv_mul_cancel,A.onSpace.identity _ Submodule.mem_top]

theorem cup_neutral : pairGrade A.dual A.onSpace 1 A.cup = A.cup := by
  apply (dualTensorHomEquiv ℂ A.space A.space).injective
  apply LinearMap.ext
  intro x
  change dualTensorHom ℂ A.space A.space _ x = dualTensorHom ℂ A.space A.space A.cup x
  rw [pairGrade,LinearMap.sum_apply,map_sum,LinearMap.sum_apply,A.cup_cancel]
  refine Eq.trans ?_ (A.onSpace.total x Submodule.mem_top)
  conv => rhs; rw [← Equiv.sum_comp (Equiv.inv G)]
  apply Finset.sum_congr rfl
  intro a _
  change dualTensorHom ℂ A.space A.space
    (TensorProduct.map (A.onSpace.grade a⁻¹).dualMap (A.onSpace.grade (a⁻¹*1)) A.cup) x =
      A.onSpace.grade a⁻¹ x
  rw [A.transport_contract,A.cup_cancel,mul_one,
    A.onSpace.orthogonal _ _ x Submodule.mem_top,ite_eq_left rfl]

noncomputable def contractDual :
    (Module.Dual ℂ A.space ⊗[ℂ] A.space) →ₗ[ℂ] Module.End ℂ (Module.Dual ℂ A.space) :=
  (Module.Dual.transpose (R := ℂ) (M := A.space) (M' := A.space)).comp
    (dualTensorHom ℂ A.space A.space)

omit [FiniteDimensional ℂ V] in
theorem contractDual_pure (f g : Module.Dual ℂ A.space) (x : A.space) :
    A.contractDual (f ⊗ₜ[ℂ] x) g = g x • f := by
  ext v
  change g (f v • x) = _
  simp [mul_comm]

theorem cup_cancel_dual (f : Module.Dual ℂ A.space) :
    A.contractDual A.cup f = f := by
  ext x
  change f (dualTensorHom ℂ A.space A.space A.cup x) = f x
  rw [cup_cancel]

theorem cup_fixed : (tensor A.dual A.onSpace).Fixed A.cup := by
  refine ⟨?_,A.cup_neutral,A.cup_invariant⟩
  generalize A.cup = z
  induction z using TensorProduct.inductionOn with
  | tmul f x => exact pure_mem A.dual A.onSpace Submodule.mem_top Submodule.mem_top
  | add _ _ hu hv => exact Submodule.add_mem _ hu hv

end WeylLib.Topo.DoubleModule
