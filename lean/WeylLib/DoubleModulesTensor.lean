import WeylLib.LocalTensor

/-! Relative tensor product on all left modules over a commutative algebra.

The two braidings need not be inverse on a boundary module. Only the
right action induced by the positive braiding is imposed. This one-sided
condition is already stable under the bimodule tensor product. -/
namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory CategoryTheory.Limits MonoidalCategory BraidedCategory
open scoped MonObj
noncomputable section
universe u v
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

def positiveBimodule : ObjectProperty A.Bi := fun M =>
  (β_ M.X A.ringObj.X).hom ≫ M.actLeft = M.actRight

instance positiveMonoidal : A.positiveBimodule.IsMonoidal where
  prop_unit := A.central_regular.1
  prop_tensor := by
    intro M N h k
    change (β_ (A.prod M N).X A.ringObj.X).hom ≫ (A.prod M N).actLeft = (A.prod M N).actRight
    have := map_epi (tensorRight A.ringObj.X) (A.π M N)
    apply (cancel_epi ((tensorRight A.ringObj.X).map (A.π M N))).mp
    change A.π M N ▷ A.ringObj.X ≫ _ = A.π M N ▷ A.ringObj.X ≫ _
    unfold positiveBimodule at h k
    rw [braiding_naturality_left_assoc,A.leftπ,A.rightπ,braiding_tensor_left_hom_assoc,
      Iso.hom_inv_id_assoc,← comp_whiskerRight_assoc,h,A.balance,
      Iso.inv_hom_id_assoc,← Category.assoc (M.X ◁ _),← whiskerLeft_comp,k]

abbrev Positive := A.positiveBimodule.FullSubcategory

def asPositive : A.Modules ⥤ A.Positive where
  obj M := ⟨A.bimodule M,rfl⟩
  map {M N} f := ObjectProperty.homMk {
    hom := f.hom
    left_act_hom := f.isModHom.smul_hom
    right_act_hom := by
      change ((β_ M.X A.X).hom ≫ γ[A.X,M.X]) ≫ f.hom =
        f.hom ▷ A.X ≫ (β_ N.X A.X).hom ≫ γ[A.X,N.X]
      rw [Category.assoc,braiding_naturality_left_assoc,f.isModHom.smul_hom]
      rfl }
  map_id _ := rfl
  map_comp _ _ := rfl

def asModule : A.Positive ⥤ A.Modules where
  obj M := {
    X := M.obj.X
    mod := {
      smul := M.obj.actLeft
      one_smul := M.obj.one_actLeft
      mul_smul := M.obj.left_assoc } }
  map f := Mod.Hom.mk' f.hom.hom f.hom.left_act_hom
  map_id _ := rfl
  map_comp _ _ := rfl

def moduleEquivalence : A.Positive ≌ A.Modules :=
  ⟨A.asModule,A.asPositive,
    (NatIso.ofComponents (fun M => ObjectProperty.isoMk _ (Bimod.isoOfIso (Iso.refl M.obj.X)
      (by change M.obj.actLeft ≫ 𝟙 _ = _ ◁ 𝟙 _ ≫ M.obj.actLeft; simp)
      (by change M.obj.actRight ≫ 𝟙 _ = 𝟙 _ ▷ _ ≫ (β_ _ _).hom ≫ M.obj.actLeft
          rw [M.property,Category.comp_id,id_whiskerRight,Category.id_comp])))
      (by
        intro M N f
        apply ObjectProperty.hom_ext
        apply Bimod.hom_ext
        change f.hom.hom ≫ 𝟙 _ = 𝟙 _ ≫ f.hom.hom
        simp)),
    (NatIso.ofComponents (fun _ => Iso.refl _) (by
      intro M N f
      apply Mod.Hom.ext
      exact (Category.comp_id f.hom).trans (Category.id_comp f.hom).symm)),
    fun M => by apply Mod.Hom.ext; exact Category.id_comp (𝟙 M.obj.X)⟩

/-- Tensoring left modules uses the relative tensor product over A. -/
scoped instance moduleMonoidal : MonoidalCategory A.Modules :=
  Monoidal.transport A.moduleEquivalence

theorem module_tensor (M N : A.Modules) : (M ⊗ N).X = A.relative M N := rfl

theorem module_unit : (𝟙_ A.Modules).X = A.X := rfl

scoped instance asPositiveMonoidal : A.asPositive.Monoidal :=
  inferInstanceAs (Monoidal.equivalenceTransported A.moduleEquivalence).inverse.Monoidal


attribute [local instance] leftColimits rightColimits

@[reassoc]
theorem quotient_left (M : A.Modules) {N K : A.Modules} (f : N ⟶ K) :
    A.quotient M N ≫ (M ◁ f).hom = M.X ◁ f.hom ≫ A.quotient M K := by
  change A.π (A.bimodule M) (A.bimodule N) ≫
    (Bimod.whiskerLeft (A.bimodule M) (A.asPositive.map f).hom).hom = _
  unfold π
  dsimp only [Bimod.whiskerLeft]
  erw [ι_colimMap,parallelPairHom_app_one]
  rfl

@[reassoc]
theorem quotient_right {M N : A.Modules} (f : M ⟶ N) (K : A.Modules) :
    A.quotient M K ≫ (f ▷ K).hom = f.hom ▷ K.X ≫ A.quotient N K := by
  change A.π (A.bimodule M) (A.bimodule K) ≫
    (Bimod.whiskerRight (A.asPositive.map f).hom (A.bimodule K)).hom = _
  unfold π
  dsimp only [Bimod.whiskerRight]
  erw [ι_colimMap,parallelPairHom_app_one]
  rfl

abbrev reinsert (M : A.Positive) := (A.moduleEquivalence.unitIso.app M).hom.hom
abbrev remove (M : A.Positive) := (A.moduleEquivalence.unitIso.app M).inv.hom

theorem π_remove_right (M : A.Positive) (K : A.Bi) :
    A.π (A.bimodule (A.asModule.obj M)) K ≫ (Bimod.whiskerRight (A.remove M) K).hom =
      A.π M.obj K := by
  unfold π
  dsimp only [Bimod.whiskerRight]
  erw [ι_colimMap,parallelPairHom_app_one]
  change 𝟙 M.obj.X ▷ K.X ≫ _ = _
  erw [id_whiskerRight,Category.id_comp]
  rfl

theorem π_remove_left (M : A.Bi) (N : A.Positive) :
    A.π M (A.bimodule (A.asModule.obj N)) ≫ (Bimod.whiskerLeft M (A.remove N)).hom =
      A.π M N.obj := by
  unfold π
  dsimp only [Bimod.whiskerLeft]
  erw [ι_colimMap,parallelPairHom_app_one]
  change M.X ◁ 𝟙 N.obj.X ≫ _ = _
  erw [whiskerLeft_id,Category.id_comp]
  rfl

theorem π_reinsert_left (M : A.Bi) (N : A.Positive) :
    A.π M N.obj ≫ (Bimod.whiskerLeft M (A.reinsert N)).hom =
      A.π M (A.bimodule (A.asModule.obj N)) := by
  unfold π
  dsimp only [Bimod.whiskerLeft]
  erw [ι_colimMap,parallelPairHom_app_one]
  change M.X ◁ 𝟙 N.obj.X ≫ _ = _
  erw [whiskerLeft_id,Category.id_comp]
  rfl

@[reassoc]
theorem π_associator (M N K : A.Bi) :
    A.π M N ▷ K.X ≫ A.π (A.prod M N) K ≫ Bimod.AssociatorBimod.hom M N K =
      (α_ _ _ _).hom ≫ M.X ◁ A.π N K ≫ A.π M (A.prod N K) := by
  unfold π Bimod.AssociatorBimod.hom
  erw [coequalizer.π_desc]
  unfold Bimod.AssociatorBimod.homAux
  erw [π_tensor_id_preserves_coequalizer_inv_desc]

@[reassoc]
theorem quotient_assoc (M N K : A.Modules) :
    A.quotient M N ▷ K.X ≫ A.quotient (M ⊗ N) K ≫ (α_ M N K).hom.hom =
      (α_ _ _ _).hom ≫ M.X ◁ A.quotient N K ≫ A.quotient M (N ⊗ K) := by
  let U := A.asPositive.obj M
  let V := A.asPositive.obj N
  let W := A.asPositive.obj K
  change A.π U.obj V.obj ▷ W.obj.X ≫ A.π (A.bimodule (A.asModule.obj (U ⊗ V))) W.obj ≫
    ((Bimod.whiskerRight (A.remove (U ⊗ V)) W.obj).hom ≫
      Bimod.AssociatorBimod.hom U.obj V.obj W.obj ≫
      (Bimod.whiskerLeft U.obj (A.reinsert (V ⊗ W))).hom) = _
  erw [← Category.assoc (A.π _ _),A.π_remove_right, A.π_associator_assoc]
  erw [A.π_reinsert_left U.obj (V ⊗ W)]
  rfl

theorem quotient_leftUnit (M : A.Modules) :
    A.quotient (𝟙_ A.Modules) M ≫ (λ_ M).hom.hom = γ[A.X,M.X] := by
  change A.π (A.bimodule (A.asModule.obj (𝟙_ A.Positive))) (A.bimodule M) ≫
    ((Bimod.whiskerRight (A.remove (𝟙_ A.Positive)) (A.bimodule M)).hom ≫
      Bimod.LeftUnitorBimod.hom (A.bimodule M)) ≫ 𝟙 M.X = _
  erw [Category.comp_id,← Category.assoc,A.π_remove_right]
  unfold π Bimod.LeftUnitorBimod.hom
  erw [coequalizer.π_desc]
  rfl

theorem quotient_rightUnit (M : A.Modules) :
    A.quotient M (𝟙_ A.Modules) ≫ (ρ_ M).hom.hom = A.rightAction M := by
  change A.π (A.bimodule M) (A.bimodule (A.asModule.obj (𝟙_ A.Positive))) ≫
    ((Bimod.whiskerLeft (A.bimodule M) (A.remove (𝟙_ A.Positive))).hom ≫
      Bimod.RightUnitorBimod.hom (A.bimodule M)) ≫ 𝟙 M.X = _
  erw [Category.comp_id,← Category.assoc,A.π_remove_left]
  unfold π Bimod.RightUnitorBimod.hom
  erw [coequalizer.π_desc]
  rfl

end
end WeylLib.Topo.CondensableAlgebra
