import Mathlib.Algebra.Category.FGModuleCat.Basic
import Mathlib.Algebra.Module.TransferInstance
import Mathlib.LinearAlgebra.Trace
import Mathlib.CategoryTheory.Monoidal.Mod
import Mathlib.CategoryTheory.Idempotents.Basic
import Mathlib.CategoryTheory.Monoidal.Rigid.OfEquivalence
import Mathlib.CategoryTheory.Preadditive.Schur
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.CategoryTheory.Abelian.Basic
import Mathlib.CategoryTheory.Monoidal.Linear
import Mathlib.CategoryTheory.Monoidal.Rigid.Basic
import Mathlib.CategoryTheory.Monoidal.CommMon_
import Mathlib.CategoryTheory.Simple
import Mathlib.Analysis.Complex.Basic
import WeylLib.Boundary

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj

universe v u

class FusionCategory (C : Type u) where
  [category : Category.{v} C]
  [abelian : Abelian C]
  [biproducts : HasFiniteBiproducts C]
  [linear : Linear ℂ C]
  [monoidal : MonoidalCategory C]
  [tensorAdditive : MonoidalPreadditive C]
  [tensorLinear : MonoidalLinear ℂ C]
  [rigid : RigidCategory C]
  homFinite : ∀ X Y : C, FiniteDimensional ℂ (X ⟶ Y)
  unitSimple : Simple (𝟙_ C)
  rank : Nat
  representative : Fin rank → C
  simple : ∀ i, Simple (representative i)
  distinct : ∀ i j, Nonempty (representative i ≅ representative j) → i = j
  decompose : ∀ X : C, ∃ (n : Nat) (f : Fin n → Fin rank),
    Nonempty (X ≅ ⨁ (fun i => representative (f i)))
  fpdim : C → ℝ
  dim_iso : ∀ {X Y}, (X ≅ Y) → fpdim X = fpdim Y
  dim_unit : fpdim (𝟙_ C) = 1
  dim_positive : ∀ i, 0 < fpdim (representative i)
  dim_sum : ∀ {n} (f : Fin n → C), fpdim (⨁ f) = ∑ i, fpdim (f i)
  dim_tensor : ∀ X Y, fpdim (X ⊗ Y) = fpdim X * fpdim Y

attribute [instance_reducible, instance] FusionCategory.category FusionCategory.abelian FusionCategory.linear
  FusionCategory.monoidal FusionCategory.rigid
attribute [instance] FusionCategory.biproducts FusionCategory.tensorAdditive FusionCategory.tensorLinear

theorem charge_selection {C : Type u} [F : FusionCategory C] {n : Nat}
    (q : Fin F.rank) (channels : Fin n → Fin F.rank) (op ket : C)
    (fusion : op ⊗ ket ≅ ⨁ (fun i => F.representative (channels i)))
    (absent : ∀ i, channels i ≠ q) (amplitude : op ⊗ ket ⟶ F.representative q) :
    amplitude = 0 := by
  have vanishes : fusion.inv ≫ amplitude = 0 := by
    apply biproduct.hom_ext'
    intro i
    rw [comp_zero]
    by_contra h
    let f := biproduct.ι (fun j => F.representative (channels j)) i ≫ fusion.inv ≫ amplitude
    let := F.simple (channels i)
    let := F.simple q
    have : IsIso f := isIso_of_hom_simple h
    exact absent i (F.distinct _ _ ⟨asIso f⟩)
  simpa using congrArg (fusion.hom ≫ ·) vanishes

class ModularCategory (C : Type u) extends FusionCategory.{v} C where
  [braided : BraidedCategory C]
  twist : 𝟭 C ≅ 𝟭 C
  balance : ∀ X Y, twist.hom.app (X ⊗ Y) =
    (twist.hom.app X ⊗ₘ twist.hom.app Y) ≫ (β_ X Y).hom ≫ (β_ Y X).hom
  dual_twist : ∀ X, twist.hom.app (Xᘁ) = (twist.hom.app X)ᘁ
  nondegenerate : ∀ X : C, Simple X →
    (∀ Y, (β_ X Y).hom ≫ (β_ Y X).hom = 𝟙 (X ⊗ Y)) → Nonempty (X ≅ 𝟙_ C)

attribute [instance_reducible, instance] ModularCategory.braided

namespace ModularCategory
open Functor.LaxMonoidal Functor.OplaxMonoidal Functor.Monoidal BraidedCategory
noncomputable section
variable {A B : Type u} [Category.{v} A] [MonoidalCategory A] [BraidedCategory A]

section
variable [Category.{v} B] [MonoidalCategory B] [BraidedCategory B]

@[instance_reducible] def braidedInverse (e : B ≌ A) [e.functor.Braided] :
    letI := e.inverseMonoidal
    e.inverse.Braided := by
  letI := e.inverseMonoidal
  haveI : e.IsMonoidal := inferInstance
  refine { braided := ?_ }
  intro X Y
  apply e.functor.map_injective
  rw [← cancel_mono (e.counitIso.hom.app (Y ⊗ X)),Functor.map_comp,Functor.map_comp,
    Category.assoc,Category.assoc,e.functor_map_μ_inverse_comp_counitIso_hom_app_tensor]
  have h := e.counitIso.hom.naturality (β_ X Y).hom
  simp only [Functor.comp_map,Functor.id_map] at h
  rw [h,← Category.assoc,e.functor_map_μ_inverse_comp_counitIso_hom_app_tensor,
    Functor.map_braiding,Category.assoc,Category.assoc,Category.assoc,μ_δ_assoc]
  exact congrArg (_ ≫ ·) (braiding_naturality (e.counitIso.hom.app X) (e.counitIso.hom.app Y))

end

variable [M : ModularCategory.{v} B] (F : A ⥤ B) [F.IsEquivalence]

def pullTwist : 𝟭 A ≅ 𝟭 A :=
  NatIso.ofComponents (fun X => F.preimageIso (M.twist.app (F.obj X))) (by
    intro X Y f
    apply F.map_injective
    simpa using M.twist.hom.naturality (F.map f))

omit [MonoidalCategory A] [BraidedCategory A] in
@[simp] theorem map_pullTwist (X : A) :
    F.map ((pullTwist F).hom.app X) = M.twist.hom.app (F.obj X) :=
  F.map_preimage _

variable [F.Braided]

theorem pull_balance (X Y : A) :
    (pullTwist F).hom.app (X ⊗ Y) =
      ((pullTwist F).hom.app X ⊗ₘ (pullTwist F).hom.app Y) ≫
        (β_ X Y).hom ≫ (β_ Y X).hom := by
  apply F.map_injective
  have h := M.twist.hom.naturality (δ F X Y)
  rw [map_pullTwist,← cancel_mono (δ F X Y)]
  simp only [Functor.id_map] at h
  rw [← h,M.balance]
  simp only [Functor.map_comp,map_tensor,map_pullTwist,Functor.map_braiding,
    Functor.id_obj,Category.assoc,μ_δ,μ_δ_assoc,Category.comp_id]

abbrev pulledRigid : RigidCategory A :=
  rigidCategoryOfEquivalence (F := F) (G := F.inv) F.asEquivalence.toAdjunction

theorem pull_dual (X : A) : letI := pulledRigid F
    (pullTwist F).hom.app (Xᘁ) = ((pullTwist F).hom.app X)ᘁ := by
  let _ := pulledRigid F
  let i : F.obj (Xᘁ) ≅ (F.obj X)ᘁ := F.asEquivalence.counitIso.app ((F.obj X)ᘁ)
  have ev : F.map (ε_ X (Xᘁ)) =
      δ F _ _ ≫ (i.hom ▷ F.obj X ≫ ε_ (F.obj X) ((F.obj X)ᘁ)) ≫ ε F :=
    F.map_preimage _
  have nat := M.twist.hom.naturality i.hom
  simp only [Functor.id_map,M.dual_twist] at nat
  have step : (pullTwist F).hom.app (Xᘁ) ▷ X ≫ ε_ X (Xᘁ) =
      (Xᘁ) ◁ (pullTwist F).hom.app X ≫ ε_ X (Xᘁ) := by
    apply F.map_injective
    simp only [Functor.map_comp,map_whiskerRight,map_whiskerLeft,map_pullTwist,ev,
      Functor.id_obj,Category.assoc,μ_δ_assoc]
    rw [← Category.assoc (_ ▷ _),← comp_whiskerRight,← nat,comp_whiskerRight,
      Category.assoc,whisker_exchange_assoc]
    erw [rightAdjointMate_comp_evaluation_assoc (M.twist.hom.app (F.obj X))]
    rfl
  have t := congrArg (tensorRightHomEquiv (Xᘁ) X (Xᘁ) (𝟙_ A)) step
  rw [tensorRightHomEquiv_whiskerRight_comp_evaluation,
    tensorRightHomEquiv_whiskerLeft_comp_evaluation] at t
  exact (cancel_mono _).mp t

include F in
theorem pull_nondegenerate [Preadditive A] (X : A) [Simple X]
    (h : ∀ Y, (β_ X Y).hom ≫ (β_ Y X).hom = 𝟙 (X ⊗ Y)) : Nonempty (X ≅ 𝟙_ A) := by
  have := simple_obj F X
  have onImage (Y : A) : (β_ (F.obj X) (F.obj Y)).hom ≫ (β_ (F.obj Y) (F.obj X)).hom = 𝟙 _ := by
    have eq := congrArg (fun f : X ⊗ Y ⟶ X ⊗ Y => F.map f) (h Y)
    rw [← cancel_epi (δ F X Y),← cancel_mono (Functor.LaxMonoidal.μ F X Y)]
    simpa only [Functor.map_comp,Functor.map_braiding,Category.assoc,
      μ_δ_assoc,δ_μ,Category.id_comp,Category.comp_id] using eq.trans (F.map_id _)
  obtain ⟨a⟩ := M.nondegenerate (F.obj X) inferInstance (by
    intro Y
    let i := F.objObjPreimageIso Y
    rw [← cancel_epi (F.obj X ◁ i.hom),← Category.assoc,braiding_naturality_right,
      Category.assoc,braiding_naturality_left,← Category.assoc,onImage,
      Category.id_comp,Category.comp_id])
  exact ⟨F.preimageIso (a ≪≫ εIso F)⟩

end
end ModularCategory

structure CondensableAlgebra (C : Type u) [FusionCategory C] [BraidedCategory C]
    extends CommMon C where
  connected : Module.finrank ℂ (𝟙_ C ⟶ X) = 1
  splitMul : X ⟶ X ⊗ X
  split_id : splitMul ≫ μ[X] = 𝟙 X
  linear_left : μ[X] ≫ splitMul = (X ◁ splitMul) ≫ (α_ X X X).inv ≫ (μ[X] ▷ X)
  linear_right : μ[X] ≫ splitMul = (splitMul ▷ X) ≫ (α_ X X X).hom ≫ (X ◁ μ[X])

structure LagrangianAlgebra (C : Type u) [F : FusionCategory C] [BraidedCategory C]
    extends CondensableAlgebra C where
  maximal : F.fpdim X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2

theorem CondensableAlgebra.projector_idempotent {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : CondensableAlgebra C) :
    (μ[A.X] ≫ A.splitMul) ≫ (μ[A.X] ≫ A.splitMul) = μ[A.X] ≫ A.splitMul := by
  simp [Category.assoc, ← Category.assoc A.splitMul, A.split_id]

theorem CondensableAlgebra.slide {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : CondensableAlgebra C) :
    (A.X ◁ A.splitMul) ≫ (α_ A.X A.X A.X).inv ≫ (μ[A.X] ▷ A.X) =
      (A.splitMul ▷ A.X) ≫ (α_ A.X A.X A.X).hom ≫ (A.X ◁ μ[A.X]) :=
  A.linear_left.symm.trans A.linear_right

theorem CondensableAlgebra.crossing_projector {C : Type u} [FusionCategory C] [BraidedCategory C]
    (A : CondensableAlgebra C) :
    (β_ A.X A.X).hom ≫ μ[A.X] ≫ A.splitMul = μ[A.X] ≫ A.splitMul := by
  rw [← Category.assoc, IsCommMonObj.mul_comm]

namespace FusionCategory
variable {C : Type u} [F : FusionCategory.{v} C] {X Y : C}

theorem epi_section (f : X ⟶ Y) [Epi f] : ∃ s : Y ⟶ X, s ≫ f = 𝟙 Y := by
  classical
  obtain ⟨n,t,⟨e⟩⟩ := F.decompose Y
  let T := F.representative ∘ t
  have lift (i : Fin n) : ∃ k : T i ⟶ X, k ≫ f = biproduct.ι T i ≫ e.inv := by
    let g := biproduct.ι T i ≫ e.inv
    let p := pullback.snd f g
    let : Simple (T i) := F.simple _
    obtain ⟨m,u,⟨a⟩⟩ := F.decompose (pullback f g)
    let U := F.representative ∘ u
    have nz : ∃ j, biproduct.ι U j ≫ a.inv ≫ p ≠ 0 := by
      by_contra! h
      have z : a.inv ≫ p = 0 := biproduct.hom_ext' _ _ (fun j => (h j).trans comp_zero.symm)
      apply id_ne_zero (T i)
      apply (cancel_epi (a.inv ≫ p)).mp
      rw [z,zero_comp,zero_comp]
    obtain ⟨j,h⟩ := nz
    let : Simple (U j) := F.simple _
    let := isIso_of_hom_simple h
    refine ⟨inv (biproduct.ι U j ≫ a.inv ≫ p) ≫ biproduct.ι U j ≫ a.inv ≫ pullback.fst f g,?_⟩
    simp only [Category.assoc,pullback.condition]
    simpa only [Category.assoc] using IsIso.inv_hom_id_assoc (biproduct.ι U j ≫ a.inv ≫ p) g
  choose k hk using lift
  refine ⟨e.hom ≫ biproduct.desc k,?_⟩
  rw [Category.assoc,← e.hom_inv_id]
  congr 1
  exact biproduct.hom_ext' _ _ (fun i => by rw [biproduct.ι_desc_assoc,hk]; rfl)

theorem mono_retraction (f : X ⟶ Y) [Mono f] : ∃ s : Y ⟶ X, f ≫ s = 𝟙 X := by
  obtain ⟨s,hs⟩ := epi_section (cokernel.π f)
  let p := 𝟙 Y - cokernel.π f ≫ s
  have z : p ≫ cokernel.π f = 0 := by simp [p,Preadditive.sub_comp,hs]
  refine ⟨Abelian.monoLift f p z,(cancel_mono f).mp ?_⟩
  rw [Category.assoc,Abelian.monoLift_comp]
  simp [p,Preadditive.comp_sub]

theorem inner_inverse (f : X ⟶ Y) : ∃ g : Y ⟶ X, f ≫ g ≫ f = f := by
  obtain ⟨s,hs⟩ := epi_section (factorThruImage f)
  obtain ⟨r,hr⟩ := mono_retraction (image.ι f)
  refine ⟨r ≫ s,?_⟩
  calc
    _ = (factorThruImage f ≫ image.ι f) ≫ (r ≫ s) ≫ (factorThruImage f ≫ image.ι f) := by
      rw [image.fac]
    _ = f := by rw [Category.assoc,Category.assoc,← Category.assoc s,hs,Category.id_comp,
      ← Category.assoc (image.ι f),hr,Category.id_comp,image.fac]

end FusionCategory

namespace CondensableAlgebra
open BraidedCategory
noncomputable section
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

abbrev Modules := Mod C A.X

def localModules : ObjectProperty A.Modules := fun M =>
  (β_ A.X M.X).hom ≫ (β_ M.X A.X).hom ≫ γ[A.X,M.X] = γ[A.X,M.X]

abbrev Local := A.localModules.FullSubcategory

theorem regular_local : A.localModules (Mod.regular A.X) := by
  change (β_ A.X A.X).hom ≫ (β_ A.X A.X).hom ≫ μ[A.X] = μ[A.X]
  rw [IsCommMonObj.mul_comm,IsCommMonObj.mul_comm]

def rightAction (M : A.Modules) : M.X ⊗ A.X ⟶ M.X :=
  (β_ M.X A.X).hom ≫ γ[A.X,M.X]

def relative (M N : A.Modules) :=
  coequalizer (A.rightAction M ▷ N.X) ((α_ M.X A.X N.X).hom ≫ M.X ◁ γ[A.X,N.X])

def quotient (M N : A.Modules) : M.X ⊗ N.X ⟶ A.relative M N :=
  coequalizer.π _ _

theorem relative_universal (M N : A.Modules) {Z : C} (f : M.X ⊗ N.X ⟶ Z)
    (balanced : A.rightAction M ▷ N.X ≫ f =
      (α_ M.X A.X N.X).hom ≫ M.X ◁ γ[A.X,N.X] ≫ f) :
    ∃! g : A.relative M N ⟶ Z, A.quotient M N ≫ g = f := by
  unfold quotient relative
  refine ⟨coequalizer.desc f (by rw [Category.assoc]; exact balanced),by simp,?_⟩
  intro g hg
  exact coequalizer.hom_ext (by rw [hg,coequalizer.π_desc])

theorem relative_left_unit (M : A.Modules) :
    ∃ e : A.relative (Mod.regular A.X) M ≅ M.X,
      A.quotient (Mod.regular A.X) M ≫ e.hom = γ[A.X,M.X] := by
  let q : A.X ⊗ M.X ⟶ A.relative (Mod.regular A.X) M := A.quotient (Mod.regular A.X) M
  have right : A.rightAction (Mod.regular A.X) = μ[A.X] := IsCommMonObj.mul_comm A.X
  obtain ⟨p,hp,_⟩ := A.relative_universal (Mod.regular A.X) M γ[A.X,M.X] (by
    rw [right]
    exact ModObj.mul_smul_self A.X M.X)
  let u := (λ_ M.X).inv ≫ η[A.X] ▷ M.X
  have bal : μ[A.X] ▷ M.X ≫ q =
      (α_ A.X A.X M.X).hom ≫ A.X ◁ γ[A.X,M.X] ≫ q := by
    erw [← right,← Category.assoc (α_ _ _ _).hom]
    exact coequalizer.condition _ _
  have fac : γ[A.X,M.X] ≫ u ≫ q = q := by
    unfold u
    rw [Category.assoc,leftUnitor_inv_naturality_assoc,whisker_exchange_assoc,
      ← Category.assoc (λ_ _).inv]
    have eq : (λ_ (A.X ⊗ M.X)).inv ≫ η[A.X] ▷ (A.X ⊗ M.X) =
        ((λ_ A.X).inv ▷ M.X) ≫ (η[A.X] ▷ A.X) ▷ M.X ≫ (α_ A.X A.X M.X).hom := by
      rw [associator_naturality_left]
      monoidal
    erw [eq,Category.assoc,Category.assoc,← bal,← comp_whiskerRight_assoc,
      ← comp_whiskerRight_assoc,Category.assoc,MonObj.one_mul,Iso.inv_hom_id,id_whiskerRight,Category.id_comp]
  have : Epi q := ⟨fun f g h => coequalizer.hom_ext h⟩
  change q ≫ p = _ at hp
  refine ⟨⟨p,u ≫ q,(cancel_epi q).mp ?_,?_⟩,hp⟩
  · rw [← Category.assoc,hp,fac,Category.comp_id]
  · unfold u
    rw [Category.assoc,hp,Category.assoc,ModObj.one_smul_self,Iso.inv_hom_id]

abbrev freeObj (X : C) : A.Modules where
  X := A.X ⊗ X
  mod := {
    smul := (α_ A.X A.X X).inv ≫ μ[A.X] ▷ X
    one_smul := by
      change η[A.X] ▷ (A.X ⊗ X) ≫ (α_ A.X A.X X).inv ≫ μ[A.X] ▷ X = (λ_ _).hom
      rw [associator_inv_naturality_left_assoc,← comp_whiskerRight,MonObj.one_mul]
      monoidal_coherence
    mul_smul := by
      let B := A.X
      let m := μ[A.X]
      change m ▷ (B ⊗ X) ≫ (α_ B B X).inv ≫ m ▷ X =
        (α_ B B _).hom ≫ B ◁ ((α_ B B X).inv ≫ m ▷ X) ≫ (α_ B B X).inv ≫ m ▷ X
      rw [associator_inv_naturality_left_assoc,← comp_whiskerRight,MonObj.mul_assoc,
        comp_whiskerRight,comp_whiskerRight,whiskerLeft_comp,Category.assoc,
        associator_inv_naturality_middle_assoc]
      monoidal }

def free : C ⥤ A.Modules where
  obj := A.freeObj
  map {X Y} f := Mod.Hom.mk' (A.X ◁ f) (by
    change ((α_ A.X A.X X).inv ≫ μ[A.X] ▷ X) ≫ A.X ◁ f =
      A.X ◁ A.X ◁ f ≫ (α_ A.X A.X Y).inv ≫ μ[A.X] ▷ Y
    rw [Category.assoc,← whisker_exchange,associator_inv_naturality_right_assoc])
  map_id X := Mod.Hom.ext (whiskerLeft_id _ _)
  map_comp f g := Mod.Hom.ext (whiskerLeft_comp _ _ _)

def extend (X : C) (M : A.Modules) (f : X ⟶ M.X) : A.freeObj X ⟶ M :=
  Mod.Hom.mk' (A.X ◁ f ≫ γ[A.X,M.X]) (by
    change ((α_ A.X A.X X).inv ≫ μ[A.X] ▷ X) ≫ A.X ◁ f ≫ γ[A.X,M.X] =
      A.X ◁ (A.X ◁ f ≫ γ[A.X,M.X]) ≫ γ[A.X,M.X]
    rw [Category.assoc,← whisker_exchange_assoc,whiskerLeft_comp,Category.assoc,
      ← associator_inv_naturality_right_assoc]
    exact congrArg (_ ≫ ·) (ModObj.mul_smul_self_flip (M := A.X) M.X).symm)

def freeHom (X : C) (M : A.Modules) : (A.freeObj X ⟶ M) ≃ (X ⟶ M.X) where
  toFun f := (λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom
  invFun := A.extend X M
  left_inv f := by
    apply Mod.Hom.ext
    have h : ((α_ A.X A.X X).inv ≫ μ[A.X] ▷ X) ≫ f.hom =
        A.X ◁ f.hom ≫ γ[A.X,M.X] := f.isModHom.smul_hom
    change A.X ◁ ((λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom) ≫ γ[A.X,M.X] = f.hom
    erw [whiskerLeft_comp,whiskerLeft_comp,Category.assoc,Category.assoc,← h,
      Category.assoc,associator_inv_naturality_middle_assoc,← comp_whiskerRight_assoc,
      MonObj.mul_one]
    monoidal
  right_inv f := by
    change (λ_ X).inv ≫ η[A.X] ▷ X ≫ A.X ◁ f ≫ γ[A.X,M.X] = f
    have h : η[A.X] ▷ M.X ≫ γ[A.X,M.X] = (λ_ M.X).hom := ModObj.one_smul_self A.X M.X
    rw [← whisker_exchange_assoc,h,leftUnitor_naturality, Iso.inv_hom_id_assoc]

theorem unit_ne_zero (A : CondensableAlgebra C) : η[A.X] ≠ 0 := by
  have : Nontrivial (𝟙_ C ⟶ A.X) :=
    Module.nontrivial_of_finrank_pos (by rw [A.connected]; exact one_pos : 0 < Module.finrank ℂ _)
  obtain ⟨f,hf⟩ := exists_ne (0 : 𝟙_ C ⟶ A.X)
  intro hz
  apply hf
  have e := MonObj.one_mul A.X
  rw [hz] at e
  calc
    f = f ≫ (λ_ A.X).inv ≫ (λ_ A.X).hom := by simp
    _ = 0 := by rw [← e]; simp

def sectionMap (M : A.Modules) : M.X ⟶ A.X ⊗ M.X :=
  (λ_ M.X).inv ≫ (η[A.X] ≫ A.splitMul) ▷ M.X ≫ (α_ A.X A.X M.X).hom ≫ A.X ◁ γ[A.X,M.X]

theorem section_action (M : A.Modules) : A.sectionMap M ≫ γ[A.X,M.X] = 𝟙 M.X := by
  unfold sectionMap
  rw [Category.assoc,Category.assoc,Category.assoc,ModObj.mul_smul_self_flip,
    Iso.hom_inv_id_assoc,← comp_whiskerRight_assoc,Category.assoc,A.split_id,Category.comp_id,
    ModObj.one_smul_self,Iso.inv_hom_id]

theorem section_natural {M N : A.Modules} (f : M ⟶ N) :
    f.hom ≫ A.sectionMap N = A.sectionMap M ≫ A.X ◁ f.hom := by
  unfold sectionMap
  rw [leftUnitor_inv_naturality_assoc,whisker_exchange_assoc,associator_naturality_right_assoc,
    Category.assoc,Category.assoc,Category.assoc,← whiskerLeft_comp,← whiskerLeft_comp,
    f.isModHom.smul_hom]
  rfl

theorem section_linear (M : A.Modules) :
    γ[A.X,M.X] ≫ A.sectionMap M =
      A.X ◁ A.sectionMap M ≫ (α_ A.X A.X M.X).inv ≫ μ[A.X] ▷ M.X := by
  let B := A.X
  let X := M.X
  let a := γ[A.X,M.X]
  let e := η[A.X] ≫ A.splitMul
  have l : (ρ_ B).inv ≫ B ◁ e ≫ (α_ B B B).inv ≫ μ[A.X] ▷ B = A.splitMul := by
    unfold e B
    rw [whiskerLeft_comp,Category.assoc,← A.linear_left,← Category.assoc _ μ[A.X],
      MonObj.mul_one,Iso.inv_hom_id_assoc]
  have r : (λ_ B).inv ≫ e ▷ B ≫ (α_ B B B).hom ≫ B ◁ μ[A.X] = A.splitMul := by
    unfold e B
    rw [comp_whiskerRight,Category.assoc,← A.linear_right,← Category.assoc _ μ[A.X],
      MonObj.one_mul,Iso.inv_hom_id_assoc]
  trans A.splitMul ▷ X ≫ (α_ B B X).hom ≫ B ◁ a
  · rw [← r,comp_whiskerRight,comp_whiskerRight,comp_whiskerRight]
    change a ≫ (λ_ X).inv ≫ e ▷ X ≫ (α_ B B X).hom ≫ B ◁ a = _
    rw [leftUnitor_inv_naturality_assoc,whisker_exchange_assoc,associator_naturality_right_assoc,
      ← whiskerLeft_comp,ModObj.mul_smul_self_flip]
    simp only [whiskerLeft_comp]
    monoidal
  · rw [← l,comp_whiskerRight,comp_whiskerRight,comp_whiskerRight]
    change _ = B ◁ ((λ_ X).inv ≫ e ▷ X ≫ (α_ B B X).hom ≫ B ◁ a) ≫
      (α_ B B X).inv ≫ μ[A.X] ▷ X
    simp only [whiskerLeft_comp,Category.assoc]
    rw [associator_inv_naturality_right_assoc,whisker_exchange]
    monoidal

def liftAction (M : A.Modules) : M ⟶ A.freeObj M.X :=
  Mod.Hom.mk' (A.sectionMap M) (A.section_linear M)

def average {M N : A.Modules} (f : M.X ⟶ N.X) : M ⟶ N :=
  A.liftAction M ≫ A.extend M.X N f

theorem average_hom {M N : A.Modules} (f : M ⟶ N) :
    A.average (M := M) (N := N) f.hom = f := by
  apply Mod.Hom.ext
  change A.sectionMap M ≫ A.X ◁ f.hom ≫ γ[A.X,N.X] = f.hom
  rw [← Category.assoc,← A.section_natural,Category.assoc,A.section_action,Category.comp_id]

theorem average_comp {L M N P : A.Modules} (f : L ⟶ M) (g : M.X ⟶ N.X) (h : N ⟶ P) :
    A.average (M := L) (N := P) (f.hom ≫ g ≫ h.hom) =
      f ≫ A.average (M := M) (N := N) g ≫ h := by
  apply Mod.Hom.ext
  change A.sectionMap L ≫ A.X ◁ (f.hom ≫ g ≫ h.hom) ≫ γ[A.X,P.X] =
    f.hom ≫ (A.sectionMap M ≫ A.X ◁ g ≫ γ[A.X,N.X]) ≫ h.hom
  rw [whiskerLeft_comp,whiskerLeft_comp,Category.assoc,Category.assoc,← Category.assoc,
    ← A.section_natural,Category.assoc,Category.assoc,Category.assoc,h.isModHom.smul_hom]
  rfl

theorem inner_inverse {M N : A.Modules} (f : M ⟶ N) : ∃ g : N ⟶ M, f ≫ g ≫ f = f := by
  obtain ⟨g,h⟩ := FusionCategory.inner_inverse f.hom
  exact ⟨A.average g,by rw [← A.average_comp f g f,h,A.average_hom]⟩

def adjunction : A.free ⊣ Mod.forget A.X :=
  Adjunction.mkOfHomEquiv {
    homEquiv := A.freeHom
    homEquiv_naturality_left_symm := by
      intro X Y M f g
      apply Mod.Hom.ext
      exact (congrArg (· ≫ γ[A.X,M.X]) (whiskerLeft_comp A.X f g)).trans
        (Category.assoc _ _ _)
    homEquiv_naturality_right := by
      intro X M N f g
      change (λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom ≫ g.hom =
        ((λ_ X).inv ≫ η[A.X] ▷ X ≫ f.hom) ≫ g.hom
      erw [Category.assoc,Category.assoc] }

end
end CondensableAlgebra

namespace LagrangianAlgebra

open Preadditive
open WeylLib.Ribbon

variable {C : Type u} [F : FusionCategory C] [BraidedCategory C]
    (A : LagrangianAlgebra C) {G : Type*} [Group G] [Fintype G] [DecidableEq G]

structure Resolution where
  count : Nat
  label : Fin count → Fin F.rank
  basis : A.X ≅ ⨁ (fun i => F.representative (label i))

noncomputable def resolution : Resolution A := by
  classical
  choose n h using (show ∃ n, ∃ f : Fin n → Fin F.rank,
    Nonempty (A.X ≅ ⨁ (fun i => F.representative (f i))) from F.decompose A.X)
  exact ⟨n,h.choose,h.choose_spec.some⟩

variable {A}
noncomputable def channel (b : Resolution A) (i : Fin b.count) : A.X ⟶ A.X :=
  b.basis.hom ≫ biproduct.π (fun j => F.representative (b.label j)) i ≫
    biproduct.ι (fun j => F.representative (b.label j)) i ≫ b.basis.inv

theorem channel_product (b : Resolution A) (i j : Fin b.count) :
    channel b i ≫ channel b j = if i = j then channel b i else 0 := by
  by_cases h : i = j
  · subst j
    simp [channel]
  · simp [channel,h,biproduct.ι_π_ne_assoc _ h]

theorem channel_sum (b : Resolution A) : ∑ i, channel b i = 𝟙 A.X := by
  unfold channel
  rw [← comp_sum]
  simp only [← Category.assoc]
  rw [← sum_comp, biproduct.total]
  simp

theorem channel_unit (b : Resolution A) :
    ∃ i, ∀ j, η[A.X] ≫ channel b j = if j = i then η[A.X] else 0 := by
  have exists_channel : ∃ i, η[A.X] ≫ channel b i ≠ 0 := by
    by_contra! h
    apply A.unit_ne_zero
    simpa [comp_sum,h] using (show η[A.X] = η[A.X] ≫ ∑ i, channel b i by
      rw [channel_sum, Category.comp_id])
  obtain ⟨i,hi⟩ := exists_channel
  obtain ⟨c,hc⟩ := (finrank_eq_one_iff_of_ne_zero' (K := ℂ) _ hi).mp A.connected η[A.X]
  refine ⟨i,fun j => ?_⟩
  have e := congrArg (fun f => f ≫ channel b j) hc
  rw [Linear.smul_comp,Category.assoc,channel_product] at e
  rw [← e]
  by_cases eq : i = j
  · subst j
    simp [hc]
  · simp [eq,Ne.symm eq]

noncomputable def seam (b : Resolution A) (i : Fin b.count) : A.X ⊗ A.X ⟶ A.X ⊗ A.X :=
  μ[A.X] ≫ channel b i ≫ A.splitMul

theorem seam_product (b : Resolution A) (i j : Fin b.count) :
    seam b i ≫ seam b j = if i = j then seam b i else 0 := by
  unfold seam
  rw [Category.assoc,Category.assoc,← Category.assoc A.splitMul,A.split_id,Category.id_comp,
    ← Category.assoc (channel b i),channel_product]
  split <;> simp

theorem seam_sum (b : Resolution A) : ∑ i, seam b i = μ[A.X] ≫ A.splitMul := by
  unfold seam
  rw [← comp_sum,← sum_comp,channel_sum,Category.id_comp]

theorem seam_vacuum (b : Resolution A) :
    ∃ i, ∀ j, (η[A.X] ≫ A.splitMul) ≫ seam b j =
      if j = i then η[A.X] ≫ A.splitMul else 0 := by
  obtain ⟨i,hi⟩ := channel_unit b
  refine ⟨i,fun j => ?_⟩
  unfold seam
  rw [Category.assoc,← Category.assoc A.splitMul,A.split_id,Category.id_comp,
    ← Category.assoc,hi]
  split <;> simp

variable (A)

structure Endpoint (G : Type*) [Group G] [Fintype G] where
  kernel : (A.X ⟶ A.X) →ₗ[ℂ] G → Matrix G G ℂ
  compose : ∀ f g a, kernel (f ≫ g) a = kernel f a * kernel g a
  translate : ∀ f a h k x, kernel f a (h*x) (k*x) = kernel f a h k
  close : ∀ f, (∑ h : G, kernel f 1 h 1) • η[A.X] = η[A.X] ≫ f

variable {A}

noncomputable def Endpoint.ribbon (E : Endpoint A G) : (A.X ⟶ A.X) →ₗ[ℂ] Ribbon G ℂ where
  toFun f p := E.kernel f p.1 p.2 1
  map_add' f g := by ext p; simp
  map_smul' r f := by ext p; simp

omit [DecidableEq G] in
theorem Endpoint.join (E : Endpoint A G) (f g : A.X ⟶ A.X) :
    mul (E.ribbon f) (E.ribbon g) = E.ribbon (f ≫ g) := by
  funext ⟨a,h⟩
  change (∑ x : G, E.kernel f a x 1 * E.kernel g a (x⁻¹*h) 1) = E.kernel (f ≫ g) a h 1
  rw [E.compose,Matrix.mul_apply]
  apply Fintype.sum_equiv ((Equiv.inv G).trans (Equiv.mulRight h))
  intro x
  change _ = E.kernel f a h (x⁻¹*h) * E.kernel g a (x⁻¹*h) 1
  rw [← E.translate f a h (x⁻¹*h) (x⁻¹*h)⁻¹]
  simp

theorem Endpoint.vacuum_channel (E : Endpoint A G) (b : Resolution A) :
    ∃ i, ∀ j, mul (E.ribbon (channel b j)) vacuum = if j = i then vacuum else 0 := by
  obtain ⟨i,hi⟩ := channel_unit b
  refine ⟨i,fun j => ?_⟩
  have weight : (∑ h : G, E.kernel (channel b j) 1 h 1) = if j = i then 1 else 0 := by
    apply smul_left_injective ℂ A.unit_ne_zero
    exact (E.close (channel b j)).trans (by rw [hi]; split <;> simp)
  funext ⟨a,h⟩
  by_cases ha : a = 1
  · subst a
    simp only [Ribbon.mul,vacuum,ite_true,← Finset.sum_mul]
    change (∑ x : G, E.kernel (channel b j) 1 x 1) * _ = _
    rw [weight]
    split <;> simp [vacuum]
  · split <;> simp [Ribbon.mul,vacuum,ha]

variable (A)

structure DoubleCut (G : Type*) [Group G] [Fintype G] [DecidableEq G] extends Endpoint A G where
  order : ∑ i, F.fpdim (F.representative i) ^ 2 = (Fintype.card G : ℝ) ^ 2
  dagger : (A.X ⟶ A.X) → (A.X ⟶ A.X)
  dagger_id : dagger (𝟙 A.X) = 𝟙 A.X
  loop : (A.X ⟶ A.X) →ₗ[ℂ] ℂ
  dimension : loop (𝟙 A.X) = (F.fpdim A.X : ℂ)
  reflect : ∀ f a h k, kernel (dagger f) a h k = star (kernel f a k h)
  trace : ∀ f, loop f = (Fintype.card G : ℂ) * ∑ a, kernel f a 1 1
  turn : ∀ f g, inner ℂ (torusState (S (toEndpoint.ribbon f))) (torusState (toEndpoint.ribbon g)) =
    loop (A.splitMul ≫ (dagger f ⊗ₘ g) ≫ (β_ A.X A.X).hom ≫ μ[A.X]) / Fintype.card G
  shear : ∀ f g, inner ℂ (torusState (T (toEndpoint.ribbon f))) (torusState (toEndpoint.ribbon g)) =
    loop (dagger f ≫ A.splitMul ≫ (β_ A.X A.X).inv ≫ μ[A.X] ≫ g) / Fintype.card G

variable {A}

theorem DoubleCut.cylinder (D : DoubleCut A G) (f g : A.X ⟶ A.X) :
    inner ℂ (torusState (D.toEndpoint.ribbon f)) (torusState (D.toEndpoint.ribbon g)) =
      D.loop (D.dagger f ≫ g) / Fintype.card G := by
  have hn : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [PiLp.inner_apply,Fintype.sum_prod_type,D.trace,mul_div_cancel_left₀ _ hn]
  apply Finset.sum_congr rfl
  intro a _
  rw [D.toEndpoint.compose,Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro h _
  rw [D.reflect]
  change inner ℂ (D.kernel f a h 1) (D.kernel g a h 1) = _
  simp [mul_comm]

theorem DoubleCut.dimension_eq (D : DoubleCut A G) :
    F.fpdim A.X = (Fintype.card G : ℝ) := by
  obtain ⟨n,f,⟨e⟩⟩ := F.decompose A.X
  apply (sq_eq_sq₀ _ (Nat.cast_nonneg _)).mp (A.maximal.trans D.order)
  rw [F.dim_iso e,F.dim_sum]
  exact Finset.sum_nonneg fun i _ => (F.dim_positive _).le

theorem DoubleCut.normalized (D : DoubleCut A G) :
    D.loop (𝟙 A.X) / Fintype.card G = 1 := by
  rw [D.dimension,D.dimension_eq,Complex.ofReal_natCast]
  exact div_self (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)

theorem DoubleCut.overlaps (D : DoubleCut A G) :
    let P := D.toEndpoint.ribbon (𝟙 A.X)
    ‖torusState P‖ = 1 ∧ inner ℂ (torusState (S P)) (torusState P) = 1 ∧
      inner ℂ (torusState (T P)) (torusState P) = 1 := by
  dsimp only
  have pos : (β_ A.X A.X).hom ≫ μ[A.X] = μ[A.X] := IsCommMonObj.mul_comm _
  have neg : (β_ A.X A.X).inv ≫ μ[A.X] = μ[A.X] := by
    rw [Iso.inv_comp_eq, pos]
  refine ⟨?_,?_,?_⟩
  · apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    rw [← inner_self_eq_norm_sq (𝕜 := ℂ), D.cylinder,D.dagger_id, Category.id_comp,D.normalized]
    simp
  · rw [D.turn,D.dagger_id,pos]
    simpa [A.split_id] using D.normalized
  · rw [D.shear,D.dagger_id,Category.id_comp, Category.comp_id,neg,A.split_id,D.normalized]

theorem DoubleCut.condensation (D : DoubleCut A G) (b : Resolution A) :
    let P := fun i => D.toEndpoint.ribbon (channel b i)
    (∀ i j, mul (P i) (P j) = if i = j then P i else 0) ∧ Consistent (∑ i, P i) := by
  dsimp only
  have orth : ∀ i j, mul (D.toEndpoint.ribbon (channel b i)) (D.toEndpoint.ribbon (channel b j)) =
      if i = j then D.toEndpoint.ribbon (channel b i) else 0 := by
    intro i j
    rw [D.toEndpoint.join,channel_product]
    split <;> simp
  obtain ⟨i,hvac⟩ := D.toEndpoint.vacuum_channel b
  refine ⟨orth,condensed_projector _ orth,condensed_vacuum _ i hvac,?_,?_⟩
  all_goals rw [← map_sum,channel_sum]
  all_goals
    obtain ⟨unit,turn,shear⟩ := D.overlaps
    obtain ⟨s,t⟩ := modular_fixed_of_overlaps _ unit turn shear
    first | exact s | exact t

end LagrangianAlgebra


namespace FusionCategory

variable {C : Type u} [F : FusionCategory.{v} C]

theorem dim_le (d e : C → ℝ)
    (pd : ∀ i, 0 < d (F.representative i)) (pe : ∀ i, 0 < e (F.representative i))
    (td : ∀ X Y, d (X ⊗ Y) = d X * d Y) (te : ∀ X Y, e (X ⊗ Y) = e X * e Y)
    (sd : ∀ X {n : Nat} (f : Fin n → Fin F.rank),
      (X ≅ ⨁ (fun i => F.representative (f i))) → d X = ∑ i, d (F.representative (f i)))
    (se : ∀ X {n : Nat} (f : Fin n → Fin F.rank),
      (X ≅ ⨁ (fun i => F.representative (f i))) → e X = ∑ i, e (F.representative (f i)))
    (X : C) : d X ≤ e X := by
  classical
  have some : (Finset.univ : Finset (Fin F.rank)).Nonempty := by
    obtain ⟨n,f,⟨iso⟩⟩ := F.decompose (𝟙_ C)
    by_cases ne : Nonempty (Fin n)
    · exact ⟨f ne.some,Finset.mem_univ _⟩
    · have := not_nonempty_iff.mp ne
      have eq := F.dim_iso iso
      simp [F.dim_unit,F.dim_sum] at eq
  obtain ⟨j,_,maximal⟩ := Finset.exists_max_image Finset.univ
    (fun i => d (F.representative i) / e (F.representative i)) some
  obtain ⟨n,f,⟨iso⟩⟩ := F.decompose (X ⊗ F.representative j)
  have h : d (X ⊗ F.representative j) * e (F.representative j) ≤
      e (X ⊗ F.representative j) * d (F.representative j) := by
    rw [sd _ f iso,se _ f iso,Finset.sum_mul,Finset.sum_mul]
    apply Finset.sum_le_sum
    intro i _
    rw [mul_comm (e _)]
    exact (div_le_div_iff₀ (pe (f i)) (pe j)).mp (maximal (f i) (Finset.mem_univ _))
  rw [td,te,mul_right_comm (e X)] at h
  exact (mul_le_mul_iff_left₀ (pd j)).mp ((mul_le_mul_iff_left₀ (pe j)).mp h)

attribute [local instance] FusionCategory.homFinite

noncomputable def fromSum {n : Nat} (f : Fin n → C) (X : C) :
    ((⨁ f) ⟶ X) ≃ₗ[ℂ] ((i : Fin n) → (f i ⟶ X)) where
  toFun g i := biproduct.ι f i ≫ g
  invFun g := biproduct.desc g
  left_inv g := by apply biproduct.hom_ext'; intro i; simp
  right_inv g := by funext i; simp
  map_add' g h := by funext i; simp
  map_smul' a g := by funext i; simp

noncomputable def toSum {n : Nat} (f : Fin n → C) (X : C) :
    (X ⟶ ⨁ f) ≃ₗ[ℂ] ((i : Fin n) → (X ⟶ f i)) where
  toFun g i := g ≫ biproduct.π f i
  invFun g := biproduct.lift g
  left_inv g := by apply biproduct.hom_ext; intro i; simp
  right_inv g := by funext i; simp
  map_add' g h := by funext i; simp
  map_smul' a g := by funext i; simp

structure Regular (R : C) : Prop where
  generates : ∀ i, 0 < Module.finrank ℂ (R ⟶ F.representative i)
  tensor : ∀ X Y : C, Module.finrank ℂ (R ⟶ X ⊗ Y) =
    Module.finrank ℂ (R ⟶ X) * Module.finrank ℂ (R ⟶ Y)

variable {R : C} (reg : Regular R)

include reg in
theorem Regular.dimension (X : C) :
    (Module.finrank ℂ (R ⟶ X) : ℝ) = F.fpdim X := by
  let d (Y : C) := (Module.finrank ℂ (R ⟶ Y) : ℝ)
  have pos (i) : 0 < d (F.representative i) := by
    unfold d
    exact_mod_cast reg.generates i
  have prod (Y Z : C) : d (Y ⊗ Z) = d Y * d Z := by simp [d,reg.tensor]
  have add (Y : C) {n : Nat} (f : Fin n → Fin F.rank)
      (iso : Y ≅ ⨁ (fun i => F.representative (f i))) :
      d Y = ∑ i, d (F.representative (f i)) := by
    unfold d
    rw [(Linear.homCongr ℂ (Iso.refl R) iso).finrank_eq,(toSum _ R).finrank_eq,
      Module.finrank_pi_fintype,Nat.cast_sum]
  have fp (Y : C) {n : Nat} (f : Fin n → Fin F.rank)
      (iso : Y ≅ ⨁ (fun i => F.representative (f i))) :
      F.fpdim Y = ∑ i, F.fpdim (F.representative (f i)) := by rw [F.dim_iso iso,F.dim_sum]
  exact le_antisymm (dim_le d F.fpdim pos F.dim_positive prod F.dim_tensor add fp X)
    (dim_le F.fpdim d F.dim_positive pos F.dim_tensor prod fp add X)


variable (closed : IsAlgClosed ℂ)

include closed in
theorem dim_by_channels (X : C) :
    F.fpdim X = ∑ i, (Module.finrank ℂ (F.representative i ⟶ X) : ℝ) *
      F.fpdim (F.representative i) := by
  classical
  let := closed
  obtain ⟨n,f,⟨iso⟩⟩ := F.decompose X
  have count (i : Fin F.rank) :
      (Module.finrank ℂ (F.representative i ⟶ X) : ℝ) =
        ∑ j, if i = f j then (1 : ℝ) else 0 := by
    rw [(Linear.homCongr ℂ (Iso.refl _) iso).finrank_eq,
      (toSum _ _).finrank_eq,Module.finrank_pi_fintype,Nat.cast_sum]
    apply Finset.sum_congr rfl
    intro j _
    have := F.simple i
    have := F.simple (f j)
    by_cases h : i = f j
    · rw [ite_eq_left h,h,finrank_endomorphism_simple_eq_one ℂ _,Nat.cast_one]
    · rw [ite_eq_right h,finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
        (fun e => h (F.distinct _ _ ⟨e⟩)),Nat.cast_zero]
  simp only [count,Finset.sum_mul,ite_mul,_root_.one_mul,zero_mul]
  rw [Finset.sum_comm,F.dim_iso iso,F.dim_sum]
  simp

include reg closed in
theorem Regular.global_dimension :
    (∑ i, F.fpdim (F.representative i) ^ 2) = F.fpdim R := by
  classical
  let := closed
  obtain ⟨n,f,⟨iso⟩⟩ := F.decompose R
  have delta (i j : Fin F.rank) :
      Module.finrank ℂ (F.representative i ⟶ F.representative j) = if i = j then 1 else 0 := by
    let := F.simple i
    let := F.simple j
    by_cases h : i = j
    · subst j
      rw [ite_eq_left rfl]
      exact finrank_endomorphism_simple_eq_one ℂ _
    · rw [ite_eq_right h]
      exact finrank_hom_simple_simple_eq_zero_of_not_iso ℂ (fun e => h (F.distinct i j ⟨e⟩))
  have count (i : Fin F.rank) : F.fpdim (F.representative i) =
      ∑ j, if f j = i then (1 : ℝ) else 0 := by
    rw [← reg.dimension,(Linear.homCongr ℂ iso (Iso.refl _)).finrank_eq,
      (fromSum _ _).finrank_eq,Module.finrank_pi_fintype]
    simp only [delta,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,Nat.cast_zero]
  calc
    _ = ∑ i, ∑ j, if f j = i then F.fpdim (F.representative i) else 0 := by
      apply Finset.sum_congr rfl
      intro i _
      rw [sq]
      conv => lhs; lhs; rw [count i]
      simp only [Finset.sum_mul,ite_mul,_root_.one_mul,zero_mul]
    _ = _ := by
      rw [Finset.sum_comm,F.dim_iso iso,F.dim_sum]
      simp

include reg closed in
theorem Regular.maximal (X : C)
    (size : Module.finrank ℂ (R ⟶ X) ^ 2 = Module.finrank ℂ (R ⟶ R)) :
    F.fpdim X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 := by
  rw [reg.global_dimension closed,← reg.dimension,← reg.dimension]
  exact_mod_cast size

end FusionCategory

end WeylLib.Topo
