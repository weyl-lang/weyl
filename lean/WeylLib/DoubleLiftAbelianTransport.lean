import WeylLib.DoubleLiftAbelianCoherence
import WeylLib.DoubleLiftAbelianWaves

/-! A scalar change of the Fourier bases implements a genuine isomorphism
of monoid objects for the same braided functor and tensorator. -/
namespace WeylLib.Topo.DoubleRep.Spectrum.Lift
open CategoryTheory MonoidalCategory MonObj
open scoped TensorProduct
noncomputable section
variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I] [DecidableEq I]
  {S : Spectrum G I} {B D : BoundaryData G} {n : ℕ} (L : S.Lift)
  (W : S.Waves B n) (V : S.Waves D n)

structure Match where
  image : ∀ a, V.label a = L.p (W.label a)
  scale : Fin n → ℂ
  ne : ∀ i, scale i ≠ 0
  preserves : ∀ a b, L.J (W.label a) (W.label b) * (B.ω (W.x a) (W.x b) : ℂ) * scale (W.mul a b) =
    scale a * scale b * (D.ω (V.x a) (V.x b) : ℂ)

namespace Match
variable {L W V} (h : L.Match W V)

def changeBasis : B.A.X.carrier ≃ₗ[ℂ] D.A.X.carrier :=
  W.basis.equiv (V.basis.unitsSMul (fun a => Units.mk0 _ (h.ne a))) (Equiv.refl _)

lemma change_wave (a : Fin n) : h.changeBasis (W.wave a) = h.scale a • V.wave a := by
  rw [← W.basis_apply,changeBasis,Module.Basis.equiv_apply]
  simp [Module.Basis.unitsSMul_apply]

def iso : L.functor.obj B.A.X ≅ D.A.X :=
  isoOfEquiv h.changeBasis (by
    constructor
    · intro g
      suffices h.changeBasis.toLinearMap.comp (S.grade L.p B.A.X g) =
          (D.A.X.data.grade g).comp h.changeBasis.toLinearMap from fun x => LinearMap.congr_fun this x
      apply W.basis.ext
      intro a
      rw [W.basis_apply,LinearMap.comp_apply,LinearMap.comp_apply,LinearEquiv.coe_coe,
        S.grade_apply L.p (W.eigen a),h.change_wave,map_smul,(V.eigen a).deg,h.image]
      split <;> simp [h.change_wave]
    · intro t
      suffices h.changeBasis.toLinearMap.comp (S.act L.p B.A.X t) =
          (D.A.X.data.act t).comp h.changeBasis.toLinearMap from fun x => LinearMap.congr_fun this x
      apply W.basis.ext
      intro a
      rw [W.basis_apply,LinearMap.comp_apply,LinearMap.comp_apply,LinearEquiv.coe_coe,
        S.act_apply L.p (W.eigen a),h.change_wave,map_smul,map_smul,h.change_wave,
        (V.eigen a).act,h.image,smul_comm])

def transport : L.functor.mapMon.obj (Mon.mk B.A.X) ≅ Mon.mk D.A.X :=
  BoundaryData.algebraIso h.iso (by
    apply eq_of_lin
    apply (W.basis.tensorProduct W.basis).ext
    rintro ⟨a,b⟩
    rw [Module.Basis.tensorProduct_apply,W.basis_apply,W.basis_apply]
    change h.changeBasis (lin μ[B.A.X] (S.join B.A.X B.A.X L.J (W.wave a ⊗ₜ[ℂ] W.wave b))) =
      lin μ[D.A.X] (TensorProduct.map h.changeBasis.toLinearMap h.changeBasis.toLinearMap
        (W.wave a ⊗ₜ[ℂ] W.wave b))
    have m : V.mul a b = W.mul a b := V.injective (by
      rw [V.product,h.image,h.image,h.image,W.product,L.mul])
    rw [TensorProduct.map_tmul,LinearEquiv.coe_coe,h.change_wave,h.change_wave,
      ← TensorProduct.smul_tmul',TensorProduct.tmul_smul,join_apply L.J (W.eigen a) (W.eigen b)]
    simp only [map_smul,W.product_wave,V.product_wave,h.change_wave,m,smul_smul,
      h.preserves])

end Match
end
end WeylLib.Topo.DoubleRep.Spectrum.Lift
