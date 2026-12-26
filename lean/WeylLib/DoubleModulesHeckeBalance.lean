import WeylLib.DoubleModulesEquivalence
import WeylLib.DoubleModulesVecTensor

/-! Compression commutes with balanced tensor products. Only the twisted
subgroup algebra acts on the identity coset, by its left representation
and the right representation obtained using the H-action. -/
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

def left (h : B.H) := X.rho (B.basis h 1)
def right (h : B.H) := (X.left h).comp (X.act h)

variable {W : Type} [AddCommGroup W] [Module ℂ W]

def Balanced (f : X.X.V ⊗[ℂ] Y.X.V →ₗ[ℂ] W) : Prop :=
  ∀ (h : B.H) (x : X.X.V) (y : Y.X.V),
    f (X.right h x ⊗ₜ[ℂ] y) = f (x ⊗ₜ[ℂ] Y.left h y)

theorem right_mul (g h : B.H) (x : X.X.V) :
    X.right h (X.right g x) = (B.ω g h : ℂ) • X.right (g*h) x := by
  unfold right left
  rw [LinearMap.comp_apply,LinearMap.comp_apply,LinearMap.comp_apply,X.equivariant,X.product,
    B.act,one_mul,inside,map_smul,X.multiply]
  have gh : h * source g h = g*h := by simp [source,mul_assoc]
  rw [gh,smul_smul,phase,← Units.val_mul,div_mul_cancel]

theorem commute_left_right (g h : B.H) (x : X.X.V) :
    X.right h (X.left g x) = X.left g (X.right h x) := by
  unfold right left
  rw [LinearMap.comp_apply,LinearMap.comp_apply,X.equivariant,B.act,one_mul,inside,
    map_smul,X.multiply,X.multiply]
  have gh : h * source g h = g*h := by simp [source,mul_assoc]
  rw [gh,smul_smul,phase,← Units.val_mul,div_mul_cancel]

variable (M N : B.Modules)

abbrev compressed : (restrict M).X.V ⊗[ℂ] (restrict N).X.V →ₗ[ℂ] (restrict (M ⊗ N)).X.V :=
  B.electric.tensorator M N

theorem compressed_val (x : B.electric.space M) (y : B.electric.space N) :
    (B.electric.tensorator M N (x ⊗ₜ[ℂ] y)).val = q M N (x.val ⊗ₜ[ℂ] y.val) := by
  change B.electric.proj (M ⊗ N) (q M N (x.val ⊗ₜ[ℂ] y.val)) = _
  rw [Electric.quotient_cut,B.electric.fixed]

theorem compressed_cut (v : M.X.carrier) (w : N.X.carrier) :
    B.electric.tensorator M N (B.electric.cut M v ⊗ₜ[ℂ] B.electric.cut N w) =
      B.electric.cut (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) := by
  apply Subtype.ext
  rw [compressed_val]
  exact Electric.quotient_cut_pair M N v w

theorem compressed_onto : Function.Surjective (compressed M N) := by
  intro z
  change B.electric.space (M ⊗ N) at z
  obtain ⟨t,ht⟩ := onto M N z.val
  have eq : (B.electric.tensorator M N).comp
      (TensorProduct.map (B.electric.cut M) (B.electric.cut N)) =
      (B.electric.cut (M ⊗ N)).comp (q M N) :=
    TensorProduct.ext' (compressed_cut M N)
  refine ⟨TensorProduct.map (B.electric.cut M) (B.electric.cut N) t,?_⟩
  have v := LinearMap.congr_fun eq t
  rw [LinearMap.comp_apply,LinearMap.comp_apply,ht] at v
  exact v.trans (Subtype.ext z.property)

theorem right_val (h : B.H) (x : B.electric.space M) :
    ((restrict M).right h x : B.electric.space M).val =
      Relative.right M x.val (B.basis h 1) := by
  rw [right_basis]
  simp only [source,inv_one,one_mul,mul_one]
  rfl

theorem compressed_balanced : Balanced (restrict M) (restrict N) (compressed M N) := by
  intro h x y
  apply Subtype.ext
  change (B.electric.tensorator M N _).val = (B.electric.tensorator M N _).val
  erw [compressed_val,compressed_val,right_val]
  exact balance M N _ _ _

theorem cut_right (x : B.V) (v : M.X.carrier) :
    B.electric.proj M (Relative.right M v x) =
      Relative.right M (B.electric.proj M v) x := by
  have h (w : M.X.carrier) : B.electric.proj M w = Relative.right M w (e B) :=
    (Electric.right_unit_block M _ _).symm
  rw [h,h,Relative.right_mul,Relative.right_mul,central x]

theorem cut_component (x : B.H) (v : M.X.carrier) :
    B.electric.cut M (Relative.right M v (B.basis x 1)) =
      (restrict M).right x (B.electric.cut M v) := by
  apply Subtype.ext
  erw [right_val]
  exact cut_right M _ _

theorem cut_vanish {g : G} (hg : g ∉ B.H) (x : B.H) (v : M.X.carrier) :
    B.electric.cut M (actOn M x g v) = 0 := by
  apply Subtype.ext
  change operation M (e B) (operation M _ v) = 0
  rw [operation_mul,← central,vanish x hg,map_zero,LinearMap.zero_apply]

theorem compressed_factor (f : (restrict M).X.V ⊗[ℂ] (restrict N).X.V →ₗ[ℂ] W)
    (h : Balanced (restrict M) (restrict N) f) :
    ∃ g : (restrict (M ⊗ N)).X.V →ₗ[ℂ] W, g.comp (compressed M N) = f := by
  let l := f.comp (TensorProduct.map (B.electric.cut M) (B.electric.cut N))
  obtain ⟨r,hr⟩ := balanced M N l (by
    intro v x t w
    change f (B.electric.cut M (Relative.right M v (B.basis x t)) ⊗ₜ[ℂ] B.electric.cut N w) =
      f (B.electric.cut M v ⊗ₜ[ℂ] B.electric.cut N (actOn N x t w))
    by_cases ht : t ∈ B.H
    · have s := B.shift x ⟨t,ht⟩ 1
      rw [mul_one] at s
      unfold actOn
      erw [s,map_smul,map_smul,map_smul,LinearMap.smul_apply,map_smul,
        TensorProduct.tmul_smul,TensorProduct.smul_tmul,TensorProduct.tmul_smul,
        map_smul,map_smul,cut_component]
      have t' (a : B.H) : B.electric.cut N (operation N (B.basis a 1) w) =
          (restrict N).left a (B.electric.cut N w) := Subtype.ext (commute N _ _)
      erw [t']
      exact congrArg (_ • ·) (h _ _ _)
    · erw [right_basis,cut_vanish M ht,cut_vanish N ht,
        TensorProduct.zero_tmul,TensorProduct.tmul_zero])
  refine ⟨r.comp (B.electric.space (M ⊗ N)).subtype,?_⟩
  apply TensorProduct.ext'
  intro x y
  change B.electric.space M at x
  change B.electric.space N at y
  change r (B.electric.tensorator M N (x ⊗ₜ[ℂ] y)).val = _
  rw [compressed_val,← LinearMap.comp_apply,hr]
  change f (B.electric.cut M x.val ⊗ₜ[ℂ] B.electric.cut N y.val) = _
  erw [show B.electric.cut M x.val = x from Subtype.ext x.property,
    show B.electric.cut N y.val = y from Subtype.ext y.property]

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
