import WeylLib.FreeHom
import Mathlib.Analysis.Complex.Polynomial.Basic

namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory Limits
universe v u

theorem simple_of_rank {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
    (A : CondensableAlgebra C) (M : A.Modules) (h : Module.finrank ℂ (M ⟶ M) = 1) :
    Simple M where
  mono_isIso_iff_nonzero {N} f _ := by
    have ne : 𝟙 M ≠ 0 := by
      let _ := Module.nontrivial_of_finrank_pos (show 0 < Module.finrank ℂ (M ⟶ M) by omega)
      obtain ⟨g,hg⟩ := exists_ne (0 : M ⟶ M)
      exact fun z => hg (by rw [← Category.id_comp g,z,zero_comp])
    constructor
    · intro _ z
      exact ne ((IsIso.inv_hom_id f).symm.trans ((congrArg (inv f ≫ ·) z).trans comp_zero))
    · intro nz
      obtain ⟨g,t⟩ := A.inner_inverse f
      obtain ⟨c,e⟩ := (finrank_eq_one_iff_of_ne_zero' (K:=ℂ) _ ne).mp h (g ≫ f)
      have one : c = 1 := by
        apply smul_left_injective ℂ nz
        change c • f = (1:ℂ) • f
        rw [← e,Linear.comp_smul,Category.comp_id] at t
        exact t.trans (one_smul ℂ f).symm
      rw [one,one_smul] at e
      exact ⟨g,(cancel_mono f).mp (by rw [Category.assoc,t,Category.id_comp]),e.symm⟩

/-- Every simple module receives a nonzero map from some free module.
If the free modules on the given bulk simples are simple, this is an isomorphism. -/
theorem free_exhaustive {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
    (A : CondensableAlgebra C) {I : Type*} (X : I → C)
    (exhaustive : ∀ Y : C, Simple Y → ∃ a, Nonempty (Y ≅ X a))
    (simple : ∀ a, Simple (A.freeObj (X a))) (M : A.Modules) [Simple M] :
    ∃ a, Nonempty (M ≅ A.freeObj (X a)) := by
  have existsRep : ∃ i, A.branch i M ≠ 0 := by
    by_contra! h
    have pos := ModuleStructure.weight_pos A M
    unfold CondensableAlgebra.weight at pos
    rw [A.restriction inferInstance M] at pos
    simp [h] at pos
  obtain ⟨i,t⟩ := existsRep
  let F : FusionCategory C := inferInstance
  let _ := F.simple i
  obtain ⟨a,⟨e⟩⟩ := exhaustive (F.representative i) inferInstance
  let _ := simple a
  have h : 0 < Module.finrank ℂ (A.freeObj (X a) ⟶ M) := by
    rw [(A.freeHomLinear (X a) M).finrank_eq,
      (Linear.homCongr ℂ e.symm (Iso.refl M.X)).finrank_eq]
    exact Nat.pos_of_ne_zero t
  let _ := Module.nontrivial_of_finrank_pos h
  obtain ⟨f,hf⟩ := exists_ne (0 : A.freeObj (X a) ⟶ M)
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  let _ := isIso_of_hom_simple hf
  exact ⟨a,⟨(asIso f).symm⟩⟩
end WeylLib.Topo.CondensableAlgebra
