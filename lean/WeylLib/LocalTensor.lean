import Mathlib.CategoryTheory.Monoidal.Transport
import Mathlib.CategoryTheory.Bicategory.End
import Mathlib.CategoryTheory.Monoidal.Subcategory
import WeylLib.ModuleStructure
import Mathlib.CategoryTheory.Monoidal.Bimod

namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj BraidedCategory
open scoped MonoidalCategory
noncomputable section
universe u v
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

abbrev ringObj : Mon C := A.toCommMon.toMon

theorem middle (M : A.Modules) :
    γ[A.X,M.X] ▷ A.X ≫ A.rightAction M =
      (α_ A.X M.X A.X).hom ≫ A.X ◁ A.rightAction M ≫ γ[A.X,M.X] := by
  unfold rightAction
  erw [braiding_naturality_left_assoc,braiding_tensor_left_hom_assoc,
    ModObj.mul_smul_self_flip,Iso.hom_inv_id_assoc,
    ← comp_whiskerRight_assoc,IsCommMonObj.mul_comm,whiskerLeft_comp,
    Category.assoc (A.X ◁ _),ModObj.mul_smul_self_flip]

def bimodule (M : A.Modules) : Bimod A.ringObj A.ringObj where
  X := M.X
  actLeft := γ[A.X,M.X]
  one_actLeft := ModObj.one_smul_self A.X M.X
  left_assoc := ModObj.mul_smul_self A.X M.X
  actRight := A.rightAction M
  actRight_one := by
    change M.X ◁ η[A.X] ≫ (β_ M.X A.X).hom ≫ γ[A.X,M.X] = (ρ_ M.X).hom
    rw [braiding_naturality_right_assoc,ModObj.one_smul_self,braiding_tensorUnit_right]
    simp
  right_assoc := by
    change M.X ◁ μ[A.X] ≫ (β_ M.X A.X).hom ≫ γ[A.X,M.X] =
      (α_ M.X A.X A.X).inv ≫ ((β_ M.X A.X).hom ≫ γ[A.X,M.X]) ▷ A.X ≫ A.rightAction M
    rw [braiding_naturality_right_assoc,braiding_tensor_right_hom_assoc,
      comp_whiskerRight,Category.assoc _ (γ[A.X,M.X] ▷ _),A.middle]
    unfold rightAction
    rw [whiskerLeft_comp,Category.assoc (A.X ◁ _),ModObj.mul_smul_self_flip]
  middle_assoc := A.middle M

local instance leftColimits (X : C) : PreservesColimitsOfSize.{0,0} (tensorLeft X) :=
  (tensorLeftAdjunction (ᘁX) X).leftAdjoint_preservesColimits

local instance rightColimits (X : C) : PreservesColimitsOfSize.{0,0} (tensorRight X) :=
  (tensorRightAdjunction X (Xᘁ)).leftAdjoint_preservesColimits

abbrev Bi := Bimod A.ringObj A.ringObj

def central : ObjectProperty A.Bi := fun M =>
  (β_ M.X A.ringObj.X).hom ≫ M.actLeft = M.actRight ∧
  (β_ A.ringObj.X M.X).hom ≫ M.actRight = M.actLeft

theorem central_bimodule (M : A.Local) : A.central (A.bimodule M.obj) :=
  ⟨rfl,M.property⟩

theorem central_regular : A.central (Bimod.regular A.ringObj) :=
  ⟨IsCommMonObj.mul_comm A.X,IsCommMonObj.mul_comm A.X⟩

abbrev prod (M N : A.Bi) : A.Bi := M.tensorBimod N

def π (M N : A.Bi) : M.X ⊗ N.X ⟶ (A.prod M N).X :=
  coequalizer.π (M.actRight ▷ N.X) ((α_ M.X A.ringObj.X N.X).hom ≫ M.X ◁ N.actLeft)

instance epi_π (M N : A.Bi) : Epi (A.π M N) := ⟨fun _ _ h => coequalizer.hom_ext h⟩

theorem balance (M N : A.Bi) :
    M.actRight ▷ N.X ≫ A.π M N = (α_ M.X A.ringObj.X N.X).hom ≫ M.X ◁ N.actLeft ≫ A.π M N := by
  rw [← Category.assoc (α_ _ _ _).hom]
  exact coequalizer.condition _ _

theorem leftπ (M N : A.Bi) :
    A.ringObj.X ◁ A.π M N ≫ (A.prod M N).actLeft =
      (α_ A.ringObj.X M.X N.X).inv ≫ M.actLeft ▷ N.X ≫ A.π M N :=
  Bimod.TensorBimod.whiskerLeft_π_actLeft M N

theorem rightπ (M N : A.Bi) :
    A.π M N ▷ A.ringObj.X ≫ (A.prod M N).actRight =
      (α_ M.X N.X A.ringObj.X).hom ≫ M.X ◁ N.actRight ≫ A.π M N :=
  Bimod.TensorBimod.π_tensor_id_actRight M N

omit [BraidedCategory C] in
theorem map_epi (T : C ⥤ C) {X Y : C} (f : X ⟶ Y) [Epi f] : Epi (T.map f) := by
  obtain ⟨g,h⟩ := FusionCategory.epi_section f
  have eq : T.map g ≫ T.map f = 𝟙 _ := by rw [← T.map_comp,h,T.map_id]
  exact ⟨fun a b e => by
    simpa only [← Category.assoc,eq,Category.id_comp] using congrArg (T.map g ≫ ·) e⟩

theorem central_prod {M N : A.Bi} (h : A.central M) (k : A.central N) :
    A.central (A.prod M N) := by
  constructor
  · have := map_epi (tensorRight A.ringObj.X) (A.π M N)
    apply (cancel_epi ((tensorRight A.ringObj.X).map (A.π M N))).mp
    change A.π M N ▷ A.ringObj.X ≫ _ = A.π M N ▷ A.ringObj.X ≫ _
    rw [braiding_naturality_left_assoc,A.leftπ,A.rightπ,braiding_tensor_left_hom_assoc,
      Iso.hom_inv_id_assoc,← comp_whiskerRight_assoc,h.1,A.balance,
      Iso.inv_hom_id_assoc,← Category.assoc (M.X ◁ _),← whiskerLeft_comp,k.1]
  · have := map_epi (tensorLeft A.ringObj.X) (A.π M N)
    apply (cancel_epi ((tensorLeft A.ringObj.X).map (A.π M N))).mp
    change A.ringObj.X ◁ A.π M N ≫ _ = A.ringObj.X ◁ A.π M N ≫ _
    rw [braiding_naturality_right_assoc,A.rightπ,A.leftπ,braiding_tensor_right_hom_assoc,
      Iso.inv_hom_id_assoc,← Category.assoc (M.X ◁ _),← whiskerLeft_comp,k.2,
      ← A.balance,← comp_whiskerRight_assoc,h.2]

instance monoidalBi : MonoidalCategory A.Bi := by
  letI : Bicategory (Mon C) := Bimod.monBicategory
  exact inferInstanceAs (MonoidalCategory (EndMonoidal A.ringObj))

instance centralMonoidal : A.central.IsMonoidal where
  prop_unit := A.central_regular
  prop_tensor _ _ := A.central_prod

abbrev Central := A.central.FullSubcategory

def asCentral : A.Local ⥤ A.Central where
  obj M := ⟨A.bimodule M.obj,A.central_bimodule M⟩
  map {M N} f := ObjectProperty.homMk {
    hom := f.hom.hom
    left_act_hom := f.hom.isModHom.smul_hom
    right_act_hom := by
      change ((β_ M.obj.X A.X).hom ≫ γ[A.X,M.obj.X]) ≫ f.hom.hom =
        f.hom.hom ▷ A.X ≫ (β_ N.obj.X A.X).hom ≫ γ[A.X,N.obj.X]
      rw [Category.assoc,braiding_naturality_left_assoc,f.hom.isModHom.smul_hom]
      rfl }
  map_id _ := rfl
  map_comp _ _ := rfl

def asLocal : A.Central ⥤ A.Local where
  obj M := ⟨{
    X := M.obj.X
    mod := {
      smul := M.obj.actLeft
      one_smul := M.obj.one_actLeft
      mul_smul := M.obj.left_assoc } },by
    change (β_ _ _).hom ≫ (β_ _ _).hom ≫ M.obj.actLeft = M.obj.actLeft
    rw [M.property.1,M.property.2]⟩
  map f := ObjectProperty.homMk (Mod.Hom.mk' f.hom.hom f.hom.left_act_hom)
  map_id _ := rfl
  map_comp _ _ := rfl

def localEquivalence : A.Central ≌ A.Local :=
  ⟨A.asLocal, A.asCentral,
    (NatIso.ofComponents (fun M => ObjectProperty.isoMk _ (Bimod.isoOfIso (Iso.refl M.obj.X)
      (by change M.obj.actLeft ≫ 𝟙 _ = _ ◁ 𝟙 _ ≫ M.obj.actLeft; simp)
      (by change M.obj.actRight ≫ 𝟙 _ = 𝟙 _ ▷ _ ≫ (β_ _ _).hom ≫ M.obj.actLeft
          rw [M.property.1,Category.comp_id,id_whiskerRight,Category.id_comp])))
      (by
        intro M N f
        apply ObjectProperty.hom_ext
        apply Bimod.hom_ext
        change f.hom.hom ≫ 𝟙 _ = 𝟙 _ ≫ f.hom.hom
        simp)),
    (NatIso.ofComponents (fun _ => Iso.refl _) (by intro M N f; apply ObjectProperty.hom_ext; apply Mod.Hom.ext; exact (Category.comp_id f.hom.hom).trans (Category.id_comp f.hom.hom).symm)),
    fun M => by apply ObjectProperty.hom_ext; apply Mod.Hom.ext; exact Category.id_comp (𝟙 M.obj.X)⟩

instance localMonoidal : MonoidalCategory A.Local := Monoidal.transport A.localEquivalence

instance asCentralMonoidal : A.asCentral.Monoidal :=
  inferInstanceAs (Monoidal.equivalenceTransported A.localEquivalence).inverse.Monoidal

instance asCentralEquivalence : A.asCentral.IsEquivalence :=
  inferInstanceAs A.localEquivalence.inverse.IsEquivalence

theorem local_tensor (M N : A.Local) :
    (M ⊗ N).obj.X = A.relative M.obj N.obj := rfl

theorem braided_balanced {M N : A.Bi} (h : A.central M) (k : A.central N) :
    M.actRight ▷ N.X ≫ (β_ M.X N.X).hom ≫ A.π N M =
    ((α_ M.X A.ringObj.X N.X).hom ≫ M.X ◁ N.actLeft) ≫ (β_ M.X N.X).hom ≫ A.π N M := by
  rw [braiding_naturality_left_assoc,braiding_tensor_left_hom_assoc,← h.1,
    whiskerLeft_comp,Category.assoc (N.X ◁ _),← k.2,whiskerLeft_comp,
    Category.assoc,Category.assoc,braiding_naturality_right_assoc,A.balance,
    braiding_tensor_right_hom_assoc,Iso.inv_hom_id_assoc]

def cross {M N : A.Bi} (h : A.central M) (k : A.central N) :
    (A.prod M N).X ⟶ (A.prod N M).X :=
  coequalizer.desc _ (A.braided_balanced h k)

@[reassoc]
theorem π_cross {M N : A.Bi} (h : A.central M) (k : A.central N) :
    A.π M N ≫ A.cross h k = (β_ M.X N.X).hom ≫ A.π N M :=
  coequalizer.π_desc _ _

theorem cross_linear {M N : A.Bi} (h : A.central M) (k : A.central N) :
    (A.prod M N).actLeft ≫ A.cross h k =
      A.ringObj.X ◁ A.cross h k ≫ (A.prod N M).actLeft := by
  have := map_epi (tensorLeft A.ringObj.X) (A.π M N)
  apply (cancel_epi ((tensorLeft A.ringObj.X).map (A.π M N))).mp
  change A.ringObj.X ◁ A.π M N ≫ _ = A.ringObj.X ◁ A.π M N ≫ _
  rw [← Category.assoc,A.leftπ,Category.assoc,Category.assoc,A.π_cross,
    braiding_naturality_left_assoc,braiding_tensor_left_hom_assoc,Iso.inv_hom_id_assoc,
    ← Category.assoc (A.ringObj.X ◁ A.π M N),← whiskerLeft_comp,A.π_cross,
    whiskerLeft_comp,Category.assoc _ (A.ringObj.X ◁ A.π N M),A.leftπ,
    ← A.balance,← comp_whiskerRight_assoc,k.2]

def uncross {M N : A.Bi} (h : A.central M) (k : A.central N) :
    (A.prod N M).X ⟶ (A.prod M N).X :=
  coequalizer.desc ((β_ M.X N.X).inv ≫ A.π M N) (by
    have r : (β_ A.ringObj.X N.X).inv ≫ N.actLeft = N.actRight := by
      rw [← k.2,Iso.inv_hom_id_assoc]
    have l : (β_ M.X A.ringObj.X).inv ≫ M.actRight = M.actLeft := by
      rw [← h.1,Iso.inv_hom_id_assoc]
    change N.actRight ▷ M.X ≫ _ = ((α_ _ _ _).hom ≫ N.X ◁ M.actLeft) ≫ _
    rw [braiding_inv_naturality_left_assoc,braiding_tensor_right_inv_assoc,← r,
      whiskerLeft_comp,Category.assoc (M.X ◁ _),← l,whiskerLeft_comp,
      Category.assoc,Category.assoc,braiding_inv_naturality_right_assoc,A.balance,
      braiding_tensor_left_inv_assoc,Iso.inv_hom_id_assoc])

@[reassoc]
theorem π_uncross {M N : A.Bi} (h : A.central M) (k : A.central N) :
    A.π N M ≫ A.uncross h k = (β_ M.X N.X).inv ≫ A.π M N :=
  coequalizer.π_desc _ _

def crossing (M N : A.Central) : M ⊗ N ≅ N ⊗ M :=
  ObjectProperty.isoMk _ (Bimod.isoOfIso {
    hom := A.cross M.property N.property
    inv := A.uncross M.property N.property
    hom_inv_id := by
      apply (cancel_epi (A.π M.obj N.obj)).mp
      erw [A.π_cross_assoc,A.π_uncross,Iso.hom_inv_id_assoc,Category.comp_id]
    inv_hom_id := by
      apply (cancel_epi (A.π N.obj M.obj)).mp
      erw [A.π_uncross_assoc,A.π_cross,Iso.inv_hom_id_assoc,Category.comp_id] }
    (A.cross_linear M.property N.property) (by
      have mn := A.central_prod M.property N.property
      have nm := A.central_prod N.property M.property
      change (A.prod M.obj N.obj).actRight ≫ _ = _ ▷ A.ringObj.X ≫ (A.prod N.obj M.obj).actRight
      rw [← mn.1,← nm.1,Category.assoc,A.cross_linear,braiding_naturality_left_assoc]))

def forgetC : A.Central ⥤ C where
  obj M := M.obj.X
  map f := f.hom.hom
  map_id _ := rfl
  map_comp _ _ := rfl

instance : A.forgetC.Faithful :=
  ⟨fun h => ObjectProperty.hom_ext _ (Bimod.hom_ext _ _ h)⟩

def q (M N : A.Central) :
    A.forgetC.obj M ⊗ A.forgetC.obj N ⟶ A.forgetC.obj (M ⊗ N) := A.π M.obj N.obj

instance (M N : A.Central) : Epi (A.q M N) := A.epi_π _ _

@[reassoc]
theorem q_cross (M N : A.Central) :
    A.q M N ≫ A.forgetC.map (A.crossing M N).hom =
      (β_ (A.forgetC.obj M) (A.forgetC.obj N)).hom ≫ A.q N M :=
  A.π_cross M.property N.property

@[reassoc]
theorem q_left (M : A.Central) {N K : A.Central} (f : N ⟶ K) :
    A.q M N ≫ A.forgetC.map (M ◁ f) = A.forgetC.obj M ◁ A.forgetC.map f ≫ A.q M K := by
  change A.π M.obj N.obj ≫ (Bimod.whiskerLeft M.obj f.hom).hom = _
  unfold π
  dsimp only [Bimod.whiskerLeft]
  erw [ι_colimMap,parallelPairHom_app_one]
  rfl

@[reassoc]
theorem q_right {M N : A.Central} (f : M ⟶ N) (K : A.Central) :
    A.q M K ≫ A.forgetC.map (f ▷ K) = A.forgetC.map f ▷ A.forgetC.obj K ≫ A.q N K := by
  change A.π M.obj K.obj ≫ (Bimod.whiskerRight f.hom K.obj).hom = _
  unfold π
  dsimp only [Bimod.whiskerRight]
  erw [ι_colimMap,parallelPairHom_app_one]
  rfl

@[reassoc]
theorem q_assoc (M N K : A.Central) :
    A.q M N ▷ A.forgetC.obj K ≫ A.q (M ⊗ N) K ≫ A.forgetC.map (α_ M N K).hom =
      (α_ _ _ _).hom ≫ A.forgetC.obj M ◁ A.q N K ≫ A.q M (N ⊗ K) := by
  change A.π M.obj N.obj ▷ K.obj.X ≫ A.π (A.prod M.obj N.obj) K.obj ≫
    Bimod.AssociatorBimod.hom M.obj N.obj K.obj = _
  unfold π Bimod.AssociatorBimod.hom
  erw [coequalizer.π_desc]
  unfold Bimod.AssociatorBimod.homAux
  erw [π_tensor_id_preserves_coequalizer_inv_desc]
  rfl

@[reassoc]
theorem q_assoc_inv (M N K : A.Central) :
    A.forgetC.obj M ◁ A.q N K ≫ A.q M (N ⊗ K) ≫ A.forgetC.map (α_ M N K).inv =
      (α_ _ _ _).inv ≫ A.q M N ▷ A.forgetC.obj K ≫ A.q (M ⊗ N) K := by
  apply (cancel_epi (α_ (A.forgetC.obj M) (A.forgetC.obj N) (A.forgetC.obj K)).hom).mp
  rw [Iso.hom_inv_id_assoc,← Category.assoc _ _ (A.forgetC.map _),← Category.assoc,
    ← A.q_assoc,Category.assoc,Category.assoc,
    ← Functor.map_comp,Iso.hom_inv_id,A.forgetC.map_id,Category.comp_id]

instance centralBraided : BraidedCategory A.Central where
  braiding := A.crossing
  braiding_naturality_right M N K f := by
    apply A.forgetC.map_injective
    apply (cancel_epi (A.q M N)).mp
    rw [Functor.map_comp,Functor.map_comp,A.q_left_assoc,A.q_cross,A.q_cross_assoc,
      A.q_right,braiding_naturality_right_assoc]
  braiding_naturality_left {M N} f K := by
    apply A.forgetC.map_injective
    apply (cancel_epi (A.q M K)).mp
    rw [Functor.map_comp,Functor.map_comp,A.q_right_assoc,A.q_cross,A.q_cross_assoc,
      A.q_left,braiding_naturality_left_assoc]
  hexagon_forward M N K := by
    apply A.forgetC.map_injective
    apply (cancel_epi (A.q (M ⊗ N) K)).mp
    have h : Epi (A.q M N ▷ A.forgetC.obj K) :=
      map_epi (tensorRight (A.forgetC.obj K)) (A.q M N)
    apply (cancel_epi (A.q M N ▷ A.forgetC.obj K)).mp
    simp only [Functor.map_comp]
    rw [A.q_assoc_assoc,A.q_cross_assoc,braiding_naturality_right_assoc,A.q_assoc,
      hexagon_forward_assoc,A.q_right_assoc,← comp_whiskerRight_assoc,A.q_cross,
      comp_whiskerRight,Category.assoc,A.q_assoc_assoc,A.q_left,
      ← Category.assoc (A.forgetC.obj N ◁ A.q M K),← whiskerLeft_comp,A.q_cross,
      whiskerLeft_comp,Category.assoc]
  hexagon_reverse M N K := by
    apply A.forgetC.map_injective
    apply (cancel_epi (A.q M (N ⊗ K))).mp
    have h : Epi (A.forgetC.obj M ◁ A.q N K) :=
      map_epi (tensorLeft (A.forgetC.obj M)) (A.q N K)
    apply (cancel_epi (A.forgetC.obj M ◁ A.q N K)).mp
    simp only [Functor.map_comp]
    rw [A.q_assoc_inv_assoc,A.q_cross_assoc,braiding_naturality_left_assoc,A.q_assoc_inv,
      hexagon_reverse_assoc,A.q_left_assoc,← Category.assoc (A.forgetC.obj M ◁ A.q N K),
      ← whiskerLeft_comp,A.q_cross,whiskerLeft_comp,Category.assoc,A.q_assoc_inv_assoc,
      A.q_right,← comp_whiskerRight_assoc (A.q M K),A.q_cross,comp_whiskerRight,Category.assoc]

instance localBraided : BraidedCategory A.Local := BraidedCategory.ofFullyFaithful A.asCentral

def underlyingLocal : A.Local ⥤ C := A.asCentral ⋙ A.forgetC

instance : A.underlyingLocal.Faithful := inferInstanceAs (A.asCentral ⋙ A.forgetC).Faithful

instance : A.underlyingLocal.Additive where
  map_add := by intros; rfl

instance : A.underlyingLocal.Linear ℂ where
  map_smul := by intros; rfl

def projection (M N : A.Local) :
    A.underlyingLocal.obj M ⊗ A.underlyingLocal.obj N ⟶ A.underlyingLocal.obj (M ⊗ N) :=
  A.q (A.asCentral.obj M) (A.asCentral.obj N)

instance (M N : A.Local) : Epi (A.projection M N) := A.epi_π _ _

theorem projection_left (M : A.Local) {N K : A.Local} (f : N ⟶ K) :
    A.projection M N ≫ A.underlyingLocal.map (M ◁ f) =
      A.underlyingLocal.obj M ◁ A.underlyingLocal.map f ≫ A.projection M K :=
  A.q_left (A.asCentral.obj M) (A.asCentral.map f)

theorem projection_right {M N : A.Local} (f : M ⟶ N) (K : A.Local) :
    A.projection M K ≫ A.underlyingLocal.map (f ▷ K) =
      A.underlyingLocal.map f ▷ A.underlyingLocal.obj K ≫ A.projection N K :=
  A.q_right (A.asCentral.map f) (A.asCentral.obj K)

instance linearTensorAdd : MonoidalPreadditive A.Local where
  whiskerLeft_zero {X Y Z} := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection X Y)).mp
    simp [A.projection_left]
  zero_whiskerRight {X Y Z} := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection Y X)).mp
    simp [A.projection_right]
  whiskerLeft_add {X Y Z} f g := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection X Y)).mp
    simp [A.projection_left,Preadditive.comp_add,Preadditive.add_comp]
  add_whiskerRight {X Y Z} f g := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection Y X)).mp
    simp [A.projection_right,Preadditive.comp_add,Preadditive.add_comp]

instance linearTensor : MonoidalLinear ℂ A.Local where
  whiskerLeft_smul X _ _ z f := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection X _)).mp
    simp [A.projection_left]
  smul_whiskerRight z _ _ f X := by
    apply A.underlyingLocal.map_injective
    apply (cancel_epi (A.projection _ X)).mp
    simp [A.projection_right]

instance asCentralBraided : A.asCentral.Braided where
  braided X Y := by
    simp +instances [localBraided,BraidedCategory.ofFullyFaithful,BraidedCategory.ofFaithful]

theorem projection_cross (M N : A.Local) :
    A.projection M N ≫ A.underlyingLocal.map (β_ M N).hom =
      (β_ (A.underlyingLocal.obj M) (A.underlyingLocal.obj N)).hom ≫ A.projection N M := by
  unfold underlyingLocal
  rw [Functor.comp_map,Functor.map_braiding,Functor.map_comp,Functor.map_comp]
  have h := A.q_cross (A.asCentral.obj M) (A.asCentral.obj N)
  change A.q (A.asCentral.obj M) (A.asCentral.obj N) ≫ 𝟙 _ ≫
    A.forgetC.map (A.crossing (A.asCentral.obj M) (A.asCentral.obj N)).hom ≫ 𝟙 _ = _
  rw [Category.id_comp,Category.comp_id]
  exact h

theorem projection_monodromy (M N : A.Local) :
    A.projection M N ≫ A.underlyingLocal.map ((β_ M N).hom ≫ (β_ N M).hom) =
      (β_ (A.underlyingLocal.obj M) (A.underlyingLocal.obj N)).hom ≫
      (β_ (A.underlyingLocal.obj N) (A.underlyingLocal.obj M)).hom ≫ A.projection M N := by
  rw [Functor.map_comp,← Category.assoc,A.projection_cross,Category.assoc,A.projection_cross]

end
noncomputable section
universe u v
variable {C : Type u} [M : ModularCategory.{v} C] (A : CondensableAlgebra C)
variable (boson : M.twist.hom.app A.X = 𝟙 A.X)

def twistAction (X : A.Local) (h : M.twist.hom.app A.X = 𝟙 A.X) : X.obj ⟶ X.obj :=
  Mod.Hom.mk' (M.twist.hom.app X.obj.X) (by
    have eq := M.twist.hom.naturality (γ[A.X,X.obj.X])
    change γ[A.X,X.obj.X] ≫ M.twist.hom.app X.obj.X = M.twist.hom.app (A.X ⊗ X.obj.X) ≫ γ[A.X,X.obj.X] at eq
    erw [M.balance,h,id_tensorHom,Category.assoc] at eq
    erw [eq,Category.assoc (β_ _ _).hom,X.property]
    rfl)

include boson in
theorem LocalSpectrum.twists (D : A.LocalSpectrum) (closed : IsAlgClosed ℂ) :
    ∃ (t : Fin M.rank → ℂ) (s : Fin D.rank → ℂ),
      (∀ i, M.twist.hom.app (M.representative i) = t i • 𝟙 _) ∧
      (∀ j, M.twist.hom.app (D.obj j).obj.X = s j • 𝟙 _) ∧
      Matrix.diagonal t * D.matrix = D.matrix * Matrix.diagonal s := by
  have bulk (i) : ∃ z : ℂ, M.twist.hom.app (M.representative i) = z • 𝟙 _ := by
    have := M.simple i
    have := M.homFinite (M.representative i) (M.representative i)
    let f : M.representative i ⟶ M.representative i := M.twist.hom.app (M.representative i)
    obtain ⟨z,h⟩ := endomorphism_simple_eq_smul_id ℂ f
    exact ⟨z,h.symm⟩
  have loc (j) : ∃ z : ℂ, M.twist.hom.app (D.obj j).obj.X = z • 𝟙 _ := by
    exact D.scalar closed j (A.twistAction (D.obj j) boson)
  choose t ht using bulk
  choose s hs using loc
  refine ⟨t,s,ht,hs,?_⟩
  ext i j
  rw [Matrix.diagonal_mul,Matrix.mul_diagonal]
  by_cases b : A.branch i (D.obj j).obj = 0
  · simp [LocalSpectrum.matrix,b]
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero b)
  obtain ⟨f,hf⟩ := exists_ne (0 : M.representative i ⟶ (D.obj j).obj.X)
  have h := M.twist.hom.naturality f
  simp only [Functor.id_map,ht,hs,Linear.smul_comp,Linear.comp_smul,Category.id_comp,
    Category.comp_id] at h
  rw [smul_left_injective ℂ hf h,mul_comm]

include boson in
theorem LocalSpectrum.link_witness (D : A.LocalSpectrum) (closed : IsAlgClosed ℂ)
    {s u : Matrix (Fin M.rank) (Fin M.rank) ℂ}
    {l r : Matrix (Fin D.rank) (Fin D.rank) ℂ} {v : Fin M.rank}
    (left : u * s = 1) (right : r * l = 1)
    (tr : D.LinkTrace s r v)
    (phase : ∀ (t : Fin M.rank → ℂ) (p : Fin D.rank → ℂ),
      (∀ i, M.twist.hom.app (M.representative i) = t i • 𝟙 _) →
      (∀ j, M.twist.hom.app (D.obj j).obj.X = p j • 𝟙 _) →
      ∀ i j, tr.phase i j * p j = t i) :
    D.TraceWitness s l v := by
  obtain ⟨t,p,ht,hp,eq⟩ := D.twists A boson closed
  apply LocalSpectrum.TraceWitness.link tr left right
  ext i j : 1
  have h := congrFun (congrFun eq i) j
  rw [Matrix.diagonal_mul,Matrix.mul_diagonal,← phase t p ht hp i j] at h
  have nz : p j ≠ 0 := by
    intro z
    have a := hp j
    rw [z,zero_smul] at a
    have zero := M.twist.hom_inv_id_app (D.obj j).obj.X
    rw [a,zero_comp] at zero
    exact D.nonzero j zero.symm
  rw [mul_right_comm] at h
  exact mul_right_cancel₀ nz h

end
noncomputable section
namespace LocalSpectrum
universe u v
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
  {A : CondensableAlgebra C} (D : A.LocalSpectrum) (G : Type) [Group G] [Fintype G]

def OrbitTrace.modular (t : D.OrbitTrace G) (closed : IsAlgClosed ℂ) : D.ModularData where
  bulk := t.bulk
  localS := t.reduced
  vacuum := t.orbit (D.vacuum,1)
  unit := t.unit
  total := t.total
  condensed := t.total / Fintype.card G
  total_sq := t.total_sq
  condensed_sq := t.normalization closed
  total_pos := t.pos
  condensed_pos := div_pos t.pos (by exact_mod_cast Fintype.card_pos (α := G))
  row i := by rw [bulk,t.vacuum]
  entry := by
    rw [reduced,bulk,t.vacuum,F.dim_iso t.unit,F.dim_unit,Complex.ofReal_one,
      Complex.ofReal_div,Complex.ofReal_natCast,mul_one_div,one_div,inv_div]
  trace := .orbit t

end LocalSpectrum

end
end WeylLib.Topo.CondensableAlgebra
