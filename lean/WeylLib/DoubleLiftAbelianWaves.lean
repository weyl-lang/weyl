import WeylLib.DoubleLiftAbelianSpectrum
import WeylLib.DoubleLiftChannels

/-! Fourier eigenbasis of a subgroup algebra. A basis wave has prescribed
flux and character. The phase condition on the stabilizer allows arbitrary
normalized subgroup cocycles, including twisted boundaries. -/
namespace WeylLib.Topo.DoubleRep.Spectrum
open CategoryTheory MonoidalCategory MonObj DoubleModule
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section
variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I]
  (S : Spectrum G I) (B : BoundaryData G) {n : ℕ}

structure Waves (n : ℕ) where
  card : n = Fintype.card G
  label : Fin n → I
  injective : Function.Injective label
  x : Fin n → B.H
  flux : ∀ a, S.flux (label a) = x a
  restrict : ∀ a (h : B.H), S.phase (label a) h = (WeylLib.Ribbon.Loop.phase B.ω (x a) h : ℂ)
  mul : Fin n → Fin n → Fin n
  product : ∀ a b, label (mul a b) = S.prod (label a) (label b)

namespace Waves
variable {S B} (W : S.Waves B n)

def delta (B : BoundaryData G) (x : B.H) (t : G) : B.A.X.carrier := B.basis x t

lemma delta_grade (x : B.H) (a t : G) : B.A.X.data.grade a (delta B x t) =
    if source x.val t = a then delta B x t else 0 := B.grade x a t

lemma delta_act (x : B.H) (t u : G) : B.A.X.data.act u (delta B x t) =
    delta B x (t*u) := B.act x t u

lemma delta_shift (x h : B.H) (g : G) : delta B x (h.val*g) =
    (WeylLib.Ribbon.Loop.phase B.ω x h : ℂ) • delta B (source x h) g := B.shift x h g

lemma delta_product (x y : B.H) (t : G) :
    lin μ[B.A.X] (delta B x t ⊗ₜ[ℂ] delta B y t) =
      (B.ω x y : ℂ) • delta B (x*y) t := B.product x y t

def wave (a : Fin n) : B.A.X.carrier :=
  (Fintype.card B.H : ℂ)⁻¹ • ∑ t : G, S.phase (W.label a) t⁻¹ • delta B (W.x a) t

lemma eigen (a : Fin n) : S.Eigen B.A.X (W.label a) (W.wave a) := by
  constructor
  · simp [wave,map_sum,delta_grade,S.abelian,W.flux]
  · intro u
    simp only [wave,map_smul,map_sum,delta_act]
    rw [smul_comm (S.phase _ u)]
    congr 1
    rw [Finset.smul_sum]
    apply Fintype.sum_equiv (Equiv.mulRight u)
    intro t
    simp only [Equiv.coe_mulRight,smul_smul,← S.character,mul_inv_rev,← _root_.mul_assoc,
      mul_inv_cancel,_root_.one_mul]

lemma component (a : Fin n) (y : B.H) (g : G) :
    lin μ[B.A.X] (W.wave a ⊗ₜ[ℂ] delta B y g) =
      (S.phase (W.label a) g⁻¹ * (B.ω (W.x a) y : ℂ)) • delta B (W.x a * y) g := by
  let f : B.H → G := fun h => h.val*g
  have inj : Function.Injective f := fun _ _ e => Subtype.ext (mul_right_cancel e)
  rw [wave,← TensorProduct.smul_tmul',TensorProduct.sum_tmul,map_smul,map_sum]
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image f)),Finset.sum_image inj.injOn]
  · have e (h : B.H) :
        lin μ[B.A.X] ((S.phase (W.label a) (f h)⁻¹ • delta B (W.x a) (f h)) ⊗ₜ[ℂ] delta B y g) =
          (S.phase (W.label a) g⁻¹ * (B.ω (W.x a) y : ℂ)) • delta B (W.x a * y) g := by
      have ex : source (W.x a) h = W.x a := Subtype.ext (S.abelian _ _)
      unfold f
      rw [delta_shift,ex,← W.restrict,smul_smul,← S.character,mul_inv_rev, _root_.mul_assoc,inv_mul_cancel,
        _root_.mul_one,← TensorProduct.smul_tmul',map_smul,delta_product,smul_smul]
    simp_rw [e]
    rw [Finset.sum_const,Finset.card_univ,← Nat.cast_smul_eq_nsmul ℂ,
      inv_smul_smul₀ (show (Fintype.card B.H : ℂ) ≠ 0 by exact_mod_cast (Fintype.card_ne_zero (α := B.H)))]
  · intro t _ h
    rw [← TensorProduct.smul_tmul',map_smul]
    suffices lin μ[B.A.X] (delta B (W.x a) t ⊗ₜ[ℂ] delta B y g) = 0 by rw [this,smul_zero]
    change lin μ[B.A.X] (B.basis (W.x a) t ⊗ₜ[ℂ] B.basis y g) = (0 : B.V)
    apply Subtype.ext
    rw [B.prod_eval]
    exact separate_cosets _ _ B.cocycle _ _ _ _ (fun k e => h (Finset.mem_image.mpr ⟨k,Finset.mem_univ _,e.symm⟩))

lemma ne (a : Fin n) : W.wave a ≠ 0 := by
  intro bad
  have e := W.component a 1 1
  rw [bad,TensorProduct.zero_tmul,map_zero,inv_one,S.trivial,_root_.one_mul] at e
  have nz : delta B (W.x a * 1) 1 ≠ 0 :=
    fun h => channel_ne_zero _ _ B.cocycle _ _ (congrArg (fun v : B.V => v.val) h)
  exact smul_ne_zero (Units.ne_zero _) nz e.symm

lemma product_wave (a b : Fin n) :
    lin μ[B.A.X] (W.wave a ⊗ₜ[ℂ] W.wave b) =
      (B.ω (W.x a) (W.x b) : ℂ) • W.wave (W.mul a b) := by
  have eq : W.x (W.mul a b) = W.x a * W.x b := by
    apply Subtype.ext
    rw [← W.flux,W.product,S.degree,W.flux,W.flux]
    rfl
  rw [wave.eq_def W b,wave.eq_def W (W.mul a b),W.product,eq,TensorProduct.tmul_smul,map_smul,
    smul_comm (B.ω _ _ : ℂ)]
  congr 1
  rw [TensorProduct.tmul_sum,map_sum,Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro g _
  rw [TensorProduct.tmul_smul,map_smul,W.component,S.tensor,smul_smul,smul_smul]
  congr 1
  ac_rfl

variable [DecidableEq I]
def basis : Module.Basis (Fin n) ℂ B.A.X.carrier := by
  have li : LinearIndependent ℂ W.wave := by
    apply Fintype.linearIndependent_iff.mpr
    intro c eq a
    have e := congrArg (S.proj B.A.X (W.label a)) eq
    simp only [map_sum,map_smul,map_zero,(W.eigen _).proj,W.injective.eq_iff,smul_ite,smul_zero,
      Finset.sum_ite_eq,Finset.mem_univ,ite_true] at e
    exact (smul_eq_zero.mp e).resolve_right (W.ne a)
  exact basisOfLinearIndependentOfCardEqFinrank' W.wave li
    ((Fintype.card_fin n).trans (W.card.trans (BoundaryData.Channels.dimension B).symm))

@[simp] lemma basis_apply (a : Fin n) : W.basis a = W.wave a := by simp [basis]

end Waves
end
end WeylLib.Topo.DoubleRep.Spectrum
