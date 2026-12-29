import WeylLib.RigidFull
import WeylLib.TwistedMatrix
import WeylLib.TwistedBoundaryBasic

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Topo Limits
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Monoidal] [F.Additive] [F.Linear ℂ]

theorem full_of_detection
    (detect : ∀ X, Simple X → ∀ a : F.obj X ⟶ F.obj (𝟙_ (TwistedDouble ω)),
      a ≠ 0 → Nonempty (X ≅ 𝟙_ (TwistedDouble ω))) : F.Full := by
  apply FusionCategory.full_of_unit
  have part (X) (s : Simple X) (a : F.obj X ⟶ F.obj (𝟙_ (TwistedDouble ω))) :
      ∃ f : X ⟶ 𝟙_ (TwistedDouble ω), F.map f = a := by
    by_cases h : a = 0
    · exact ⟨0, (F.map_zero _ _).trans h.symm⟩
    obtain ⟨e⟩ := detect X s a h
    let u := Functor.Monoidal.εIso F
    let := FusionCategory.unitSimple (C := TwistedDouble ω)
    let := FusionCategory.homFinite (𝟙_ (TwistedDouble ω)) (𝟙_ (TwistedDouble ω))
    obtain ⟨c,hc⟩ := endomorphism_simple_eq_smul_id ℂ (u.hom ≫ F.map e.inv ≫ a ≫ u.inv)
    refine ⟨c • e.hom,?_⟩
    apply (cancel_epi (u.hom ≫ F.map e.inv)).mp
    apply (cancel_mono u.inv).mp
    rw [F.map_smul,Linear.comp_smul,Category.assoc,← F.map_comp,e.inv_hom_id,F.map_id,
      Category.comp_id,Linear.smul_comp,u.hom_inv_id,hc,Category.assoc,Category.assoc]
  intro X a
  obtain ⟨S⟩ := Topo.Split.Dimension.semisimple (dimension ω) X
  choose f hf using fun j => part _ (S.simple j) (F.map (S.inc j) ≫ a)
  refine ⟨∑ j, S.pr j ≫ f j,?_⟩
  have total : ∑ j, F.map (S.pr j) ≫ F.map (S.inc j) = 𝟙 (F.obj X) := by
    rw [← F.map_id, ← S.full, F.map_sum]
    exact Finset.sum_congr rfl fun j _ => (F.map_comp _ _).symm
  rw [F.map_sum]
  simpa only [F.map_comp,hf,Preadditive.sum_comp,Category.assoc,Category.id_comp] using
    congrArg (· ≫ a) total

omit [F.Monoidal] in
theorem equivalence_of_full [F.Full] [F.Faithful] : F.IsEquivalence := by
  have image (i : Fin (FusionCategory.rank (TwistedDouble ω))) :
      ∃ j, Nonempty (F.obj (FusionCategory.representative i) ≅ FusionCategory.representative j) := by
    let X := FusionCategory.representative (C := TwistedDouble ω) i
    let : Simple X := FusionCategory.simple i
    let := FusionCategory.homFinite X X
    have : Simple (F.obj X) := by
      apply simple_of_finrank_one
      have eq : Module.finrank ℂ (X ⟶ X) = Module.finrank ℂ (F.obj X ⟶ F.obj X) :=
        (LinearEquiv.ofBijective (F.mapLinearMap ℂ) ⟨F.map_injective,F.map_surjective⟩).finrank_eq
      exact eq.symm.trans (finrank_endomorphism_simple_eq_one ℂ X)
    exact simple_label (F.obj X)
  choose p hp using image
  have inj : Function.Injective p := by
    intro i j h
    refine FusionCategory.distinct _ _ ⟨F.preimageIso ((hp i).some ≪≫ ?_ ≪≫ (hp j).some.symm)⟩
    exact eqToIso (congrArg FusionCategory.representative h)
  have surj := (Finite.injective_iff_surjective).mp inj
  choose q hq using surj
  have : F.EssSurj := by
    constructor
    intro X
    obtain ⟨n,k,⟨e⟩⟩ := FusionCategory.decompose X
    let U := fun j => FusionCategory.representative (C := TwistedDouble ω) (q (k j))
    refine ⟨⨁ U,⟨F.mapBiproduct U ≪≫ biproduct.mapIso (fun j => ?_) ≪≫ e.symm⟩⟩
    exact (hp _).some ≪≫ eqToIso (congrArg FusionCategory.representative (hq _))
  exact ⟨inferInstance,inferInstance,inferInstance⟩
end
end WeylLib.Cohomology.TwistedDouble
