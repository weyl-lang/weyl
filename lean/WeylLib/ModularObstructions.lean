import WeylLib.LocalSpectrum

/-!
Necessary conditions used to reject proposed condensates and dualities.
We use unnormalized links (vacuum row equal to quantum dimensions), as in
`ModularCheck.Data`. These are implications from categorical data. They do
not reconstruct an algebra or a functor from a numerical solution.
-/
namespace WeylLib.Topo
open CategoryTheory CategoryTheory.Limits MonoidalCategory
open Functor.Monoidal BraidedCategory
noncomputable section
universe v u

namespace LagrangianAlgebra
variable {C : Type u} [M : ModularCategory.{v} C] (A : LagrangianAlgebra C)

/-- Multiplicities of the underlying object of the regular module. -/
def multiplicity (i : Fin M.rank) := Module.finrank ℂ (M.representative i ⟶ A.X)

/-- The spin test needs no information about the local module spectrum. -/
theorem spin_of_multiplicity (boson : M.twist.hom.app A.X = 𝟙 A.X)
    (t : Fin M.rank → ℂ) (spins : ∀ i, M.twist.hom.app (M.representative i) = t i • 𝟙 _)
    (i : Fin M.rank) (nonzero : A.multiplicity i ≠ 0) : t i = 1 := by
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero nonzero)
  obtain ⟨f,hf⟩ := exists_ne (0 : M.representative i ⟶ A.X)
  have h := M.twist.hom.naturality f
  simp only [Functor.id_map, boson, spins, Linear.smul_comp, Category.id_comp] at h
  change f ≫ 𝟙 A.X = t i • f at h
  rw [Category.comp_id] at h
  exact smul_left_injective ℂ hf (h.symm.trans (one_smul ℂ f).symm)

/-- The four boundary tests follow from maximality, trivial twist of the
algebra and a modular trace witness for its local spectrum. -/
theorem necessary (closed : IsAlgClosed ℂ) (D : A.toCondensableAlgebra.LocalSpectrum)
    (S : D.ModularData) (boson : M.twist.hom.app A.X = 𝟙 A.X)
    (t : Fin M.rank → ℂ) (spins : ∀ i, M.twist.hom.app (M.representative i) = t i • 𝟙 _) :
    A.multiplicity S.vacuum = 1 ∧
    (∑ i, (A.multiplicity i : ℝ) * M.fpdim (M.representative i)) = S.total ∧
    (∀ i, A.multiplicity i ≠ 0 → t i = 1) ∧
    (∀ i, ∑ j, (S.total * S.bulk i j) * (A.multiplicity j : ℂ) =
      S.total * (A.multiplicity i : ℂ)) := by
  have onlyVac := (D.maximal_iff closed S).mp A.maximal
  have one : S.condensed = 1 := by
    apply (sq_eq_sq₀ S.condensed_pos.le zero_le_one).mp
    rw [S.condensed_sq, D.trivial_iff.mpr onlyVac, one_pow]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold multiplicity
    rw [(Linear.homCongr ℂ S.unit (Iso.refl _)).finrank_eq]
    exact A.connected
  · have dim : M.fpdim A.X = S.total :=
      (sq_eq_sq₀ A.positive.le S.total_pos.le).mp (A.maximal.trans S.total_sq.symm)
    exact (A.restriction closed (Mod.regular A.X)).symm.trans dim
  · exact A.spin_of_multiplicity boson t spins
  · intro i
    have h := congrFun (congrFun S.intertwines i) D.vacuum
    rw [Matrix.mul_apply, Matrix.mul_apply, Finset.sum_eq_single_of_mem D.vacuum
      (Finset.mem_univ D.vacuum) (fun j _ ne => (ne (onlyVac j)).elim), S.entry, one,
      Complex.ofReal_one, div_one, mul_one] at h
    simp only [CondensableAlgebra.LocalSpectrum.matrix, D.unit] at h
    simp only [mul_assoc, ← Finset.mul_sum]
    exact congrArg ((S.total : ℂ) * ·) h
end LagrangianAlgebra

namespace ModularCategory
variable {C : Type u} [M : ModularCategory.{v} C]

/-- Closing an endomorphism in the positive-dimension normalization. Each
simple block contributes its ordinary matrix trace weighted by its dimension. -/
def linkTrace {X : C} (f : X ⟶ X) : ℂ :=
  ∑ i, (M.fpdim (M.representative i) : ℂ) *
    LinearMap.trace ℂ (M.representative i ⟶ X) (Linear.rightComp ℂ _ f)

/-- Hopf link and single positive kink, in the same normalization as
`linkTrace`. The latter is divided by the dimension of its strand. -/
def linkS (i j : Fin M.rank) :=
  linkTrace ((β_ (M.representative i) (M.representative j)).hom ≫
    (β_ (M.representative j) (M.representative i)).hom)

/-- The opposite orientation used by the conjugated character formula for D(G). -/
def inverseLinkS (i j : Fin M.rank) :=
  linkTrace ((β_ (M.representative j) (M.representative i)).inv ≫
    (β_ (M.representative i) (M.representative j)).inv)

def linkT (i : Fin M.rank) :=
  linkTrace (β_ (M.representative i) (M.representative i)).hom / M.fpdim (M.representative i)

variable (F : C ⥤ C) [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F]
  (p : Fin M.rank → Fin M.rank)
  (image : ∀ i, F.obj (M.representative i) ≅ M.representative (p i))

include image in
omit [F.IsEquivalence] [Functor.Linear ℂ F] in
theorem preserves_dimension (X : C) : M.fpdim (F.obj X) = M.fpdim X := by
  let d (Y : C) := M.fpdim (F.obj Y)
  have pos (i) : 0 < d (M.representative i) := by
    unfold d
    rw [M.dim_iso (image i)]
    exact M.dim_positive _
  have prod (Y Z : C) : d (Y ⊗ Z) = d Y * d Z := by
    unfold d
    rw [← M.dim_iso (μIso F Y Z), M.dim_tensor]
  have add (Y : C) {n : Nat} (f : Fin n → Fin M.rank)
      (iso : Y ≅ ⨁ (fun i => M.representative (f i))) :
      d Y = ∑ i, d (M.representative (f i)) := by
    unfold d
    rw [M.dim_iso (F.mapIso iso ≪≫ F.mapBiproduct _), M.dim_sum]
    rfl
  have fp (Y : C) {n : Nat} (f : Fin n → Fin M.rank)
      (iso : Y ≅ ⨁ (fun i => M.representative (f i))) :
      M.fpdim Y = ∑ i, M.fpdim (M.representative (f i)) := by rw [M.dim_iso iso, M.dim_sum]
  exact le_antisymm (FusionCategory.dim_le d M.fpdim pos M.dim_positive prod M.dim_tensor add fp X)
    (FusionCategory.dim_le M.fpdim d M.dim_positive pos M.dim_tensor prod fp add X)

include image in
omit [F.Braided] [F.Additive] [Functor.Linear ℂ F] in
theorem bijective_on_simples : Function.Bijective p := by
  apply Finite.injective_iff_bijective.mp
  intro i j h
  apply M.distinct
  exact ⟨F.preimageIso (image i ≪≫ eqToIso (congrArg M.representative h) ≪≫ (image j).symm)⟩

include image in
theorem preserves_linkTrace {X Y : C} (f : X ⟶ X) (g : Y ⟶ Y)
    (e : F.obj X ≅ Y) (h : F.map f ≫ e.hom = e.hom ≫ g) :
    linkTrace g = linkTrace f := by
  unfold linkTrace
  rw [← Equiv.sum_comp (Equiv.ofBijective p (bijective_on_simples F p image))]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Equiv.ofBijective_apply, ← M.dim_iso (image i), preserves_dimension F p image]
  congr 1
  let r : (M.representative i ⟶ X) ≃ₗ[ℂ] (M.representative (p i) ⟶ Y) :=
    (LinearEquiv.ofBijective (F.mapLinearMap ℂ)
      ⟨F.map_injective, F.map_surjective⟩).trans (Linear.homCongr ℂ (image i) e)
  rw [← LinearMap.trace_conj' (Linear.rightComp ℂ (M.representative i) f) r]
  congr 1
  ext a
  obtain ⟨b,rfl⟩ := r.surjective a
  rw [LinearEquiv.conj_apply_apply]
  rw [LinearEquiv.symm_apply_apply]
  change (((image i).inv ≫ F.map b) ≫ e.hom) ≫ g = ((image i).inv ≫ F.map (b ≫ f)) ≫ e.hom
  rw [F.map_comp]
  simp only [Category.assoc, h]

omit [F.IsEquivalence] [F.Additive] [Functor.Linear ℂ F] in
private def tensorImage (i j : Fin M.rank) :
    F.obj (M.representative i ⊗ M.representative j) ≅
    M.representative (p i) ⊗ M.representative (p j) :=
  (μIso F _ _).symm ≪≫ (image i ⊗ᵢ image j)

include image in
omit [F.IsEquivalence] [F.Additive] [Functor.Linear ℂ F] in
private theorem braid (i j : Fin M.rank) :
    F.map (β_ (M.representative i) (M.representative j)).hom ≫
      (tensorImage F p image j i).hom =
    (tensorImage F p image i j).hom ≫ (β_ (M.representative (p i)) (M.representative (p j))).hom := by
  simp [tensorImage, Functor.map_braiding, Functor.Monoidal.μ_δ_assoc]

include image in
omit [F.IsEquivalence] [F.Additive] [Functor.Linear ℂ F] in
private theorem inverse_braid (i j : Fin M.rank) :
    F.map (β_ (M.representative j) (M.representative i)).inv ≫
      (tensorImage F p image j i).hom =
    (tensorImage F p image i j).hom ≫ (β_ (M.representative (p j)) (M.representative (p i))).inv := by
  rw [← cancel_mono (β_ (M.representative (p j)) (M.representative (p i))).hom,
    Category.assoc, Category.assoc, Iso.inv_hom_id, Category.comp_id,
    ← braid F p image j i, ← Category.assoc, ← F.map_comp, Iso.inv_hom_id, F.map_id, Category.id_comp]

include image in
/-- A linear braided autoequivalence induces a permutation fixing the vacuum
and preserving the two link tables. No twist-preservation hypothesis on the
functor is required for the kink formula. -/
theorem necessary (vac : Fin M.rank) (unit : M.representative vac ≅ 𝟙_ C) :
    Function.Bijective p ∧ p vac = vac ∧
    (∀ i, linkT (p i) = linkT i) ∧ (∀ i j, linkS (p i) (p j) = linkS i j) ∧
    (∀ i j, inverseLinkS (p i) (p j) = inverseLinkS i j) := by
  refine ⟨bijective_on_simples F p image, ?_, ?_, ?_, ?_⟩
  · exact M.distinct _ _ ⟨(image vac).symm ≪≫ F.mapIso unit ≪≫ (εIso F).symm ≪≫ unit.symm⟩
  · intro i
    unfold linkT
    rw [← M.dim_iso (image i), preserves_dimension F p image]
    exact congrArg (· / (M.fpdim (M.representative i) : ℂ))
      (preserves_linkTrace F p image _ _ (tensorImage F p image i i) (braid F p image i i))
  · intro i j
    apply preserves_linkTrace F p image _ _ (tensorImage F p image i j)
    rw [Functor.map_comp, Category.assoc, braid F p image j i,
      ← Category.assoc, braid F p image i j, Category.assoc]
  · intro i j
    apply preserves_linkTrace F p image _ _ (tensorImage F p image i j)
    rw [Functor.map_comp, Category.assoc, inverse_braid F p image j i,
      ← Category.assoc, inverse_braid F p image i j, Category.assoc]

end ModularCategory
end
end WeylLib.Topo
