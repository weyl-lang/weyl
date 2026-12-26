import WeylLib.DoubleLiftCocycle
import WeylLib.DoubleLiftTrace
import WeylLib.DoubleLiftRelabelBoundary
import WeylLib.DoubleAlgebraCertificate
import Mathlib.LinearAlgebra.Basis.SMul

/-! Finite witnesses for an actual cocycle twist, its action on simple
objects, and the induced change of basis of each boundary algebra. -/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop RibbonCheck
open scoped TensorProduct
noncomputable section
variable {G : Type} [Group G]

namespace CocycleLift
open BoundaryData

def ofTable (m : ℕ) (hm : m ≠ 0) (f : G → G → ℕ)
    (normal : ∀ a, f 1 a = 0)
    (c : ∀ a b t, (f a b + f (a*b) t) % m = (f b t + f a (b*t)) % m) :
    CocycleLift G where
  ω a b := root m ^ f a b
  cocycle a b t := by
    rw [← pow_add,← pow_add,← power_root hm,c,power_root hm]
  normalized a := by rw [normal,pow_zero]

variable [Fintype G] [DecidableEq G] (L : CocycleLift G)

theorem character_transform (X : DoubleRep G) (a t : G) :
    character (L.functor.obj X) a t = (phase L.ω a t : ℂ) * character X a t := by
  have act : (L.act X t).comp (X.data.grade a) =
      (phase L.ω a t : ℂ) • (X.data.act t).comp (X.data.grade a) := by
    ext x
    exact L.act_apply ((X.data.orthogonal a a x (X.mem _)).trans (ite_eq_left rfl)) t
  change LinearMap.trace ℂ X.carrier ((L.act X t).comp (X.data.grade a)) = _
  rw [act,map_smul,smul_eq_mul]
  rfl

theorem action_on_simples {m r : ℕ} {v : TraceInput G r} {l : Fin m ≃ G} {phi : Value}
    (n d : ℕ) (hn : n ≠ 0) (hd : d ≠ 0) (f p : G → G → ℕ)
    (hω : ∀ a t, L.ω a t = root (n*d) ^ f a t)
    (ratio : ∀ a t, a*t = t*a → (d * p a t + f t a) % (n*d) = f a t % (n*d))
    (rel : Scalar.eval (root n : ℂ) phi + (root n : ℂ) ^ phi.length = 0)
    (pos : 0 < phi.length) (h : v.Valid l phi)
    (π : Fin r → Fin r) (ok : ∀ i a t, a*t = t*a →
      RibbonCheck.mul phi (List.replicate (p a t) 0 ++ [1]) (v.χ i a t) = v.χ (π i) a t)
    (R : (v.table (root n : ℂ)).Realization) (i : Fin r) :
    Nonempty (L.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (π i))) := by
  apply R.image_of_character L.functor
  intro a t
  rw [L.character_transform,R.character_eq]
  by_cases c : Commute a t
  · have eq : root n ^ p a t = phase L.ω a t := by
      rw [phase_commute _ c,hω,hω,div_eq_mul_inv,eq_mul_inv_iff_mul_eq,← root_mul n d hn hd,← pow_mul,
        ← pow_add,← power_root (mul_ne_zero hn hd),ratio _ _ c.eq,power_root (mul_ne_zero hn hd)]
    change _ * Scalar.eval (root n : ℂ) (v.χ i a t) = Scalar.eval (root n : ℂ) (v.χ (π i) a t)
    rw [← ok _ _ _ c.eq,(Scalar.product _ rel pos _ _ (h.trace_eval rel pos i a t).1).2,
      Scalar.append,Scalar.zero,← eq,Units.val_pow_eq_pow_val]
    simp [Scalar.eval]
  · rw [R.support _ _ _ c,R.support _ _ _ c,mul_zero]
end CocycleLift

namespace BoundaryData.Channels
variable [Fintype G] [DecidableEq G] {B C : BoundaryData G} {n : ℕ}
  (P : B.Channels n) (Q : C.Channels n) (L : CocycleLift G) (r : Fin n → ℂˣ)

structure Weighted : Prop where
  deg : ∀ i, Q.deg i = P.deg i
  move : ∀ i t, Q.move i t = P.move i t
  factor : ∀ i t, Q.factor i t * (r (P.move i t) : ℂ) =
    (r i : ℂ) * (phase L.ω (P.deg i) t : ℂ) * P.factor i t
  same : ∀ i j, Q.g i = Q.g j ↔ P.g i = P.g j
  mul : ∀ i j, P.g i = P.g j → Q.mul i j = P.mul i j
  product : ∀ i j, P.g i = P.g j → C.ω (Q.elt i) (Q.elt j) * r (P.mul i j) =
    r i * r j * L.ω (P.deg i) (P.deg j) * B.ω (P.elt i) (P.elt j)

def diagonal : C.V ≃ₗ[ℂ] B.V := Q.basis.equiv (P.basis.unitsSMul r) (Equiv.refl _)

lemma diagonal_apply (i : Fin n) : P.diagonal Q r (Q.vec i) = (r i : ℂ) • P.vec i := by
  rw [diagonal,← Q.basis_eq,Module.Basis.equiv_apply,Module.Basis.unitsSMul_apply,
    Equiv.refl_apply,P.basis_eq]
  rfl

variable {P Q L r}

def Weighted.iso (h : P.Weighted Q L r) : C.A.X ≅ L.functor.obj B.A.X :=
  isoOfEquiv (P.diagonal Q r) (by
    apply maps_of_comp
    · intro a
      apply Q.ext
      intro i
      change P.diagonal Q r (C.A.X.data.grade a (Q.vec i)) =
        B.A.X.data.grade a (P.diagonal Q r (Q.vec i))
      rw [P.diagonal_apply,Q.grade,h.deg]
      erw [map_smul (B.A.X.data.grade a) (r i : ℂ) (P.vec i),P.grade]
      split
      · exact P.diagonal_apply Q r i
      · exact (map_zero _).trans (show (r i : ℂ) • (0 : B.V) = 0 from smul_zero _).symm
    · intro t
      apply Q.ext
      intro i
      change P.diagonal Q r (C.A.X.data.act t (Q.vec i)) =
        L.act B.A.X t (P.diagonal Q r (Q.vec i))
      rw [P.diagonal_apply,Q.act,h.move,map_smul,P.diagonal_apply]
      erw [map_smul (L.act B.A.X t) (r i : ℂ) (P.vec i),L.act_apply (P.homogeneous i),P.act]
      rw [smul_smul,h.factor,← smul_smul,← smul_smul]
      rfl)

private lemma join_on_channels (L : CocycleLift G) {X : DoubleRep G} [MonObj X]
    {x y : X.carrier} {u v : G} (fx : X.data.grade u x = x) (fy : X.data.grade v y = y)
    (a b : ℂ) :
    lin μ[X] (L.join X X ((a • x) ⊗ₜ[ℂ] (b • y))) =
      (a * b * (L.ω u v : ℂ)) • lin μ[X] (x ⊗ₜ[ℂ] y) := by
  simp only [TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul,L.join_apply fx fy,
    smul_smul,_root_.mul_assoc]
  rw [_root_.mul_left_comm]

def Weighted.transport (h : P.Weighted Q L r) :
    Mon.mk C.A.X ≅ L.functor.mapMon.obj (Mon.mk B.A.X) := by
  apply algebraIso h.iso
  apply eq_of_lin
  apply Q.tensor_ext
  intro i j
  change P.diagonal Q r (lin μ[C.A.X] (Q.vec i ⊗ₜ[ℂ] Q.vec j)) =
    lin μ[B.A.X] (L.join B.A.X B.A.X (TensorProduct.map (P.diagonal Q r).toLinearMap
      (P.diagonal Q r).toLinearMap (Q.vec i ⊗ₜ[ℂ] Q.vec j)))
  simp only [TensorProduct.map_tmul,LinearEquiv.coe_coe,P.diagonal_apply,Q.product,h.same]
  erw [join_on_channels L (P.homogeneous i) (P.homogeneous j),P.product]
  split
  next eq =>
    rw [map_smul,P.diagonal_apply,h.mul i j eq,smul_smul,← Units.val_mul,h.product _ _ eq]
    simp only [Units.val_mul]
    exact mul_smul _ _ (P.vec (P.mul i j))
  next =>
    rw [map_zero]
    exact (show (_ : ℂ) • (0 : B.V) = 0 from smul_zero _).symm

/-- Express the three cocycles in a common group of roots of unity. -/
lemma scale_root (n d : ℕ) (hn : n ≠ 0) (hd : d ≠ 0) (a : ℕ) :
    root n ^ a = root (n*d) ^ (d*a) := by rw [pow_mul,root_mul n d hn hd]

variable (P Q L)

omit [DecidableEq G] in
theorem weighted_of_exponents (m : ℕ) (hm : m ≠ 0) (u v w : G → G → ℕ)
    (d : Fin n → ℕ)
    (hu : ∀ x y, B.ω x y = root m ^ u x.val y.val)
    (hv : ∀ x y, C.ω x y = root m ^ v x.val y.val)
    (hw : ∀ x y, L.ω x y = root m ^ w x y)
    (deg : ∀ i, Q.deg i = P.deg i)
    (move : ∀ i t, Q.move i t = P.move i t)
    (factor : ∀ i t,
      ((Q.exponents v i t).1 + d (P.move i t) +
        (w t (source (P.deg i) t) + (P.exponents u i t).2)) % m =
      (d i + w (P.deg i) t + (P.exponents u i t).1 + (Q.exponents v i t).2) % m)
    (same : ∀ i j, Q.g i = Q.g j ↔ P.g i = P.g j)
    (mul : ∀ i j, P.g i = P.g j → Q.mul i j = P.mul i j)
    (product : ∀ i j, P.g i = P.g j →
      (v (Q.x i) (Q.x j) + d (P.mul i j)) % m =
      (d i + d j + w (P.deg i) (P.deg j) + u (P.x i) (P.x j)) % m) :
    P.Weighted Q L (fun i => root m ^ d i) := by
  refine ⟨deg,move,?_,same,mul,?_⟩
  · intro i t
    rw [Q.factor_eq _ v hv,P.factor_eq _ u hu,phase,hw,hw,phaseValue,phaseValue,
      ← Units.val_mul,← Units.val_mul,← Units.val_mul]
    apply congrArg Units.val
    rw [div_mul_eq_mul_div,← mul_div_assoc (root m ^ d i),div_mul_div_comm,div_eq_div_iff_mul_eq_mul]
    simp only [← pow_add]
    rw [← power_root hm,factor,power_root hm]
  · intro i j eq
    rw [hv,hw,hu,← pow_add,← pow_add,← pow_add,← pow_add]
    change root m ^ (v (Q.x i) (Q.x j) + d (P.mul i j)) = _
    rw [← power_root hm,product i j eq,power_root hm]
    rfl

end BoundaryData.Channels

end
end WeylLib.Topo.DoubleRep
