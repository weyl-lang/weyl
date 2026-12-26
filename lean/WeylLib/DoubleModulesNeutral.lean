import WeylLib.DoubleModulesCoherence
import WeylLib.DoubleModulesMagnetic

/-! At a full-subgroup boundary, the neutral part of the relative tensor
product is the tensor product of the neutral parts. Move a homogeneous shift
on the second factor across the balancing relation. This also accounts for
the projective phase of the inverse shift. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
open scoped CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}


open Relative Corner
namespace Magnetic
variable (all : ∀ g : G, g ∈ B.H) (M N : B.Modules)

def rightShift (g : G) : Module.End ℂ M.X.carrier :=
  (Relative.right M).flip (B.basis ⟨g,all g⟩ 1)

theorem right_product (a b : G) (v : M.X.carrier) :
    rightShift all M b (rightShift all M a v) =
      (phaseOf all a b : ℂ) • rightShift all M (a*b) v := by
  change Relative.right M (Relative.right M v _) _ = _
  rw [Relative.right_mul,B.product,map_smul]
  rfl

theorem right_one (v : M.X.carrier) : rightShift all M 1 v = v := by
  change Relative.right M v (B.basis ⟨1,all 1⟩ 1) = _
  rw [right_basis]
  simp only [source,inv_one,one_mul,M.X.data.identity _ (M.X.mem _)]
  exact shift_one all M v

def reduce :
    M.X.carrier ⊗[ℂ] N.X.carrier →ₗ[ℂ] B.magnetic.space M ⊗[ℂ] B.magnetic.space N :=
  ∑ a : G, ((phaseOf all a⁻¹ a : ℂ)⁻¹) •
    TensorProduct.map ((B.magnetic.cut M).comp (rightShift all M a))
      ((B.magnetic.cut N).comp (shiftBy all N a⁻¹))

theorem neutral {w : N.X.carrier} (hw : N.X.data.grade 1 w = w) (a : G) :
    N.X.data.grade a w = if a = 1 then w else 0 := by
  simpa only [hw] using N.X.data.orthogonal a 1 w (N.X.mem w)

theorem reduce_shift (a : G) (v : M.X.carrier) (w : N.X.carrier)
    (hw : N.X.data.grade 1 w = w) :
    reduce all M N (v ⊗ₜ[ℂ] shiftBy all N a w) =
      B.magnetic.cut M (rightShift all M a v) ⊗ₜ[ℂ] B.magnetic.cut N w := by
  rw [reduce,LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [LinearMap.smul_apply,TensorProduct.map_tmul,LinearMap.comp_apply,LinearMap.comp_apply,
      product,inv_mul_cancel,shift_one,map_smul,TensorProduct.tmul_smul,
      inv_smul_smul₀ (Units.ne_zero _)]
  · intro b _ hb
    have z : B.magnetic.cut N (shiftBy all N b⁻¹ (shiftBy all N a w)) = 0 := by
      apply Subtype.ext
      change N.X.data.grade 1 (shiftBy all N b⁻¹ (shiftBy all N a w)) = 0
      have ne : a⁻¹*b ≠ 1 := fun h => hb (inv_mul_eq_one.mp h).symm
      rw [grade,inv_inv,mul_one,grade,neutral N hw,ite_eq_right ne,map_zero,map_zero]
    rw [LinearMap.smul_apply,TensorProduct.map_tmul,LinearMap.comp_apply,LinearMap.comp_apply,
      z,TensorProduct.tmul_zero,smul_zero]

theorem balanced_shift (a : G) (v : M.X.carrier) (w : N.X.carrier) :
    reduce all M N (rightShift all M a v ⊗ₜ[ℂ] w) =
    reduce all M N (v ⊗ₜ[ℂ] shiftBy all N a w) := by
  let r := TensorProduct.curry (reduce all M N)
  have e : r (rightShift all M a v) = (r v).comp (shiftBy all N a) := by
    apply generated all
    intro b x hx
    change reduce all M N (rightShift all M a v ⊗ₜ[ℂ] shiftBy all N b x) =
      reduce all M N (v ⊗ₜ[ℂ] shiftBy all N a (shiftBy all N b x))
    rw [reduce_shift all M N b _ x hx,right_product,product,TensorProduct.tmul_smul,
      map_smul,map_smul,reduce_shift all M N _ _ x hx,TensorProduct.smul_tmul,TensorProduct.tmul_smul]
  exact LinearMap.congr_fun e w

include all in
theorem injective : Function.Injective (B.magnetic.compare M N) := by
  obtain ⟨r,hr⟩ := balanced M N (reduce all M N) (by
    intro v x t w
    have s := B.shift x ⟨t,all t⟩ 1
    rw [mul_one] at s
    rw [s,map_smul,TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul,channel all,
      TensorProduct.tmul_smul,map_smul]
    exact congrArg (_ • ·) (balanced_shift all M N (source x.val t) v w))
  have inv : r.comp (B.magnetic.compare M N) = LinearMap.id := by
    apply TensorProduct.ext'
    intro x y
    rw [LinearMap.comp_apply,compare_apply,← LinearMap.comp_apply,hr]
    have e := reduce_shift all M N 1 x.val y.val y.property
    rw [shift_one,right_one] at e
    exact e.trans (congrArg₂ (TensorProduct.tmul ℂ)
      (show B.magnetic.cut M x.val = x from Subtype.ext x.property)
      (show B.magnetic.cut N y.val = y from Subtype.ext y.property))
  exact Function.LeftInverse.injective (fun t => LinearMap.congr_fun inv t)

theorem grade_one (v : M.X.carrier) (w : N.X.carrier) (hw : N.X.data.grade 1 w = w) :
    B.magnetic.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) =
      q M N (M.X.data.grade 1 v ⊗ₜ[ℂ] w) := by
  change (M ⊗ N).X.data.grade 1 _ = _
  rw [Relative.grade,Finset.sum_eq_single_of_mem 1 (Finset.mem_univ _)]
  · rw [inv_one,mul_one,hw]
  · intro b _ hb
    rw [mul_one,neutral N hw,ite_eq_right (mt inv_eq_one.mp hb),TensorProduct.tmul_zero,map_zero]

include all in
theorem quotient_range (v : M.X.carrier) (w : N.X.carrier) :
    B.magnetic.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] w)) ∈
      LinearMap.range (B.magnetic.compare M N) := by
  let t := TensorProduct.mk ℂ M.X.carrier N.X.carrier v
  refine ⟨reduce all M N (v ⊗ₜ[ℂ] w),?_⟩
  refine LinearMap.congr_fun (generated all N _ ((B.magnetic.compare M N).comp
    ((reduce all M N).comp t)) ((B.magnetic.proj (M ⊗ N)).comp ((q M N).comp t)) ?_) w
  intro a x hx
  change B.magnetic.compare M N (reduce all M N (v ⊗ₜ[ℂ] shiftBy all N a x)) =
    B.magnetic.proj (M ⊗ N) (q M N (v ⊗ₜ[ℂ] shiftBy all N a x))
  have b : q M N (rightShift all M a v ⊗ₜ[ℂ] x) = q M N (v ⊗ₜ[ℂ] shiftBy all N a x) :=
    balance M N v (B.basis ⟨a,all a⟩ 1) x
  rw [reduce_shift all M N a v x hx,← b,grade_one M N _ x hx,compare_apply]
  change q M N (_ ⊗ₜ[ℂ] N.X.data.grade 1 x) = _
  rw [hx]
  rfl

end Magnetic
end
end WeylLib.Topo.DoubleRep.BoundaryData
