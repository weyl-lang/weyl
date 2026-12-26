import WeylLib.FreeHom
import WeylLib.ModularObstructions
import Mathlib.Analysis.Complex.Polynomial.Basic

/-! The Gram matrix of restriction to the bulk is computed by the free
module adjunction. No assumptions on a list of boundary simples enter. -/
namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory Preadditive
noncomputable section
universe u v

namespace Split
variable {C : Type u} [Category.{v} C] [Preadditive C] [Linear ℂ C]
  [∀ X Y : C, FiniteDimensional ℂ (X ⟶ Y)] {X Y : C}

theorem Parts.from_rank (p : Parts X) (Y : C) :
    Module.finrank ℂ (X ⟶ Y) = ∑ i, Module.finrank ℂ (p.obj i ⟶ Y) := by
  classical
  let e : (X ⟶ Y) ≃ₗ[ℂ] ((i : p.I) → (p.obj i ⟶ Y)) := {
    toFun f i := p.inc i ≫ f
    invFun g := ∑ i, p.pr i ≫ g i
    left_inv f := by simp only [← Category.assoc,← sum_comp,p.full,Category.id_comp]
    right_inv g := by
      funext i
      dsimp only
      rw [comp_sum,Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
      · rw [← Category.assoc,p.diag,Category.id_comp]
      · intro j _ h
        rw [← Category.assoc,p.off _ _ (Ne.symm h),zero_comp]
    map_add' f g := by funext i; simp
    map_smul' a f := by funext i; simp }
  rw [e.finrank_eq,Module.finrank_pi_fintype]

theorem Parts.to_rank (p : Parts X) (Y : C) :
    Module.finrank ℂ (Y ⟶ X) = ∑ i, Module.finrank ℂ (Y ⟶ p.obj i) := by
  classical
  let e : (Y ⟶ X) ≃ₗ[ℂ] ((i : p.I) → (Y ⟶ p.obj i)) := {
    toFun f i := f ≫ p.pr i
    invFun g := ∑ i, g i ≫ p.inc i
    left_inv f := by simp only [Category.assoc,← comp_sum,p.full,Category.comp_id]
    right_inv g := by
      funext i
      dsimp only
      rw [sum_comp,Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
      · rw [Category.assoc,p.diag,Category.comp_id]
      · intro j _ h
        rw [Category.assoc,p.off _ _ h,comp_zero]
    map_add' f g := by funext i; simp
    map_smul' a f := by funext i; simp }
  rw [e.finrank_eq,Module.finrank_pi_fintype]

variable [HasKernels C]

theorem Labels.gram (L : Labels C) (p : Parts X) (q : Parts Y) :
    Module.finrank ℂ (X ⟶ Y) =
      ∑ j, Module.finrank ℂ (X ⟶ L.obj j) * Module.finrank ℂ (Y ⟶ L.obj j) := by
  classical
  have symmetry (S : C) [Simple S] :
      Module.finrank ℂ (S ⟶ Y) = Module.finrank ℂ (Y ⟶ S) := by
    rw [q.to_rank,q.from_rank]
    apply Finset.sum_congr rfl
    intro j _
    have := q.simple j
    by_cases h : Nonempty (S ≅ q.obj j)
    · rw [(finrank_hom_simple_simple_eq_one_iff ℂ _ _).mpr h,
        (finrank_hom_simple_simple_eq_one_iff ℂ _ _).mpr ⟨h.some.symm⟩]
    · rw [finrank_hom_simple_simple_eq_zero_of_not_iso ℂ (fun e => h ⟨e⟩),
        finrank_hom_simple_simple_eq_zero_of_not_iso ℂ (fun e => h ⟨e.symm⟩)]
  simp only [p.from_rank,Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  have := p.simple i
  obtain ⟨j,⟨e⟩⟩ := L.cover (p.obj i)
  rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)]
  · have := L.simple j
    rw [(finrank_hom_simple_simple_eq_one_iff ℂ _ _).mpr ⟨e.symm⟩,one_mul,
      symmetry,(Linear.homCongr ℂ (Iso.refl _) e.symm).finrank_eq]
  · intro k _ h
    have := L.simple k
    rw [finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
      (fun t => h (L.distinct _ _ ⟨t.symm ≪≫ e.symm⟩)),zero_mul]

end Split

namespace CondensableAlgebra
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
  (A : CondensableAlgebra C)

attribute [local instance] FusionCategory.homFinite

theorem free_rank (X : C) (M : A.Modules) :
    Module.finrank ℂ (A.freeObj X ⟶ M) = Module.finrank ℂ (X ⟶ M.X) := by
  exact (A.freeHomLinear X M).finrank_eq

theorem gram (L : Split.Labels A.Modules) (i j : Fin F.rank) :
    (∑ k, A.branch i (L.obj k) * A.branch j (L.obj k)) =
    Module.finrank ℂ (F.representative i ⟶ A.X ⊗ F.representative j) := by
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  obtain ⟨p⟩ := ModuleStructure.semisimple A (A.freeObj (F.representative i))
  obtain ⟨q⟩ := ModuleStructure.semisimple A (A.freeObj (F.representative j))
  have e := L.gram p q
  simp only [A.free_rank] at e
  exact e.symm

theorem detected (M : A.Modules) [Simple M] : ∃ i, A.branch i M ≠ 0 := by
  by_contra! h
  have pos := ModuleStructure.weight_pos A M
  unfold weight at pos
  rw [A.restriction inferInstance M] at pos
  simp [h] at pos

end CondensableAlgebra

namespace LagrangianAlgebra
variable {C : Type u} [M : ModularCategory.{v} C] (A : LagrangianAlgebra C)
attribute [local instance] FusionCategory.homFinite

theorem tensor_count (Y Z : C) :
    Module.finrank ℂ (Z ⟶ A.X ⊗ Y) =
      ∑ i, A.multiplicity i * Module.finrank ℂ (Z ⟶ M.representative i ⊗ Y) := by
  classical
  let b := A.resolution
  have count (i : Fin M.rank) : A.multiplicity i = ∑ j, if i = b.label j then 1 else 0 := by
    unfold multiplicity
    rw [(Linear.homCongr ℂ (Iso.refl _) b.basis).finrank_eq,
      (FusionCategory.toSum _ _).finrank_eq, Module.finrank_pi_fintype]
    apply Finset.sum_congr rfl
    intro j _
    have := M.simple i
    have := M.simple (b.label j)
    by_cases h : i = b.label j
    · rw [ite_eq_left h,h,finrank_endomorphism_simple_eq_one ℂ _]
    · rw [ite_eq_right h,finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
        (fun e => h (M.distinct _ _ ⟨e⟩))]
  simp only [count, Finset.sum_mul,ite_mul,one_mul,zero_mul]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  let e := (tensorRight Y).mapIso b.basis ≪≫ (tensorRight Y).mapBiproduct _
  exact ((Linear.homCongr ℂ (Iso.refl Z) e).finrank_eq.trans
    ((FusionCategory.toSum _ _).finrank_eq.trans (Module.finrank_pi_fintype _)))

end LagrangianAlgebra
end
end WeylLib.Topo
