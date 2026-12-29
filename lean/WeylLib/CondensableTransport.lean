import WeylLib.FreeMonoidal
import WeylLib.ModuleStructure

/-! Transport of internal modules along a linear monoidal equivalence. -/
namespace WeylLib.Topo.CondensableAlgebra.Transport
open CategoryTheory MonoidalCategory
open scoped MonObj
open Functor.LaxMonoidal
noncomputable section
universe v u
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
  {A B : CondensableAlgebra C} (F : C ⥤ C) [F.Monoidal]
  (e : Mon.mk B.X ≅ F.mapMon.obj (Mon.mk A.X))

def base : B.X ≅ F.obj A.X := (Mon.forget _).mapIso e

def tensor (X : C) : B.X ⊗ F.obj X ≅ F.obj (A.X ⊗ X) :=
  (base F e ⊗ᵢ Iso.refl _) ≪≫ Functor.Monoidal.μIso F _ _

theorem tensor_hom (X : C) :
    (tensor F e X).hom = (base F e).hom ▷ F.obj X ≫ «μ» F A.X X := by
  change ((base F e).hom ⊗ₘ 𝟙 _) ≫ _ = _
  rw [tensorHom_id]
  rfl

def action {X : C} (a : A.X ⊗ X ⟶ X) := (tensor F e X).hom ≫ F.map a

theorem unit_eq {X : C} (a : A.X ⊗ X ⟶ X) :
    η[B.X] ▷ F.obj X ≫ action F e a =
      ε F ▷ F.obj X ≫ «μ» F _ _ ≫ F.map (η[A.X] ▷ X ≫ a) := by
  have one : η[B.X] ≫ (base F e).hom = ε F ≫ F.map η[A.X] := IsMonHom.one_hom e.hom.hom
  rw [action,tensor_hom,Category.assoc,← comp_whiskerRight_assoc,one,
    comp_whiskerRight,Category.assoc,μ_natural_left_assoc,F.map_comp]

@[reassoc]
theorem action_natural {X Y : C} (f : X ⟶ Y) :
    B.X ◁ F.map f ≫ (tensor F e Y).hom =
      (tensor F e X).hom ≫ F.map (A.X ◁ f) := by
  rw [tensor_hom,tensor_hom,whisker_exchange_assoc,μ_natural_right,Category.assoc]

@[reassoc]
theorem assoc_eq (X : C) :
    μ[B.X] ▷ F.obj X ≫ (tensor F e X).hom =
      ((base F e).hom ⊗ₘ (base F e).hom) ▷ F.obj X ≫
        «μ» F A.X A.X ▷ F.obj X ≫ «μ» F (A.X ⊗ A.X) X ≫ F.map (μ[A.X] ▷ X) := by
  have m : μ[B.X] ≫ (base F e).hom =
      ((base F e).hom ⊗ₘ (base F e).hom) ≫ «μ» F A.X A.X ≫ F.map μ[A.X] :=
    IsMonHom.mul_hom e.hom.hom
  rw [tensor_hom,← comp_whiskerRight_assoc,m,comp_whiskerRight,comp_whiskerRight,
    Category.assoc,Category.assoc,μ_natural_left]

@[reassoc]
theorem assoc_tensor (X : C) :
    (α_ B.X B.X (F.obj X)).hom ≫ B.X ◁ (tensor F e X).hom ≫ (tensor F e (A.X ⊗ X)).hom =
      ((base F e).hom ⊗ₘ (base F e).hom) ▷ F.obj X ≫
        «μ» F A.X A.X ▷ F.obj X ≫ «μ» F (A.X ⊗ A.X) X ≫ F.map (α_ A.X A.X X).hom := by
  rw [tensor_hom,tensor_hom,whiskerLeft_comp,Category.assoc,
    whisker_exchange_assoc,associativity,tensorHom_def',comp_whiskerRight,
    Category.assoc,associator_naturality_left_assoc,associator_naturality_middle_assoc]

variable [F.IsEquivalence]

theorem unit_iff {X : C} (a : A.X ⊗ X ⟶ X) :
    η[B.X] ▷ F.obj X ≫ action F e a = (λ_ (F.obj X)).hom ↔
      η[A.X] ▷ X ≫ a = (λ_ X).hom := by
  rw [unit_eq,left_unitality F X,cancel_epi,cancel_epi]
  exact F.map_injective.eq_iff

theorem assoc_iff {X : C} (a : A.X ⊗ X ⟶ X) :
    μ[B.X] ▷ F.obj X ≫ action F e a =
      (α_ B.X B.X (F.obj X)).hom ≫ B.X ◁ action F e a ≫ action F e a ↔
    μ[A.X] ▷ X ≫ a = (α_ A.X A.X X).hom ≫ A.X ◁ a ≫ a := by
  rw [action,assoc_eq_assoc,whiskerLeft_comp,Category.assoc,action_natural_assoc,
    assoc_tensor_assoc,← F.map_comp,← F.map_comp,← F.map_comp,
    cancel_epi,cancel_epi,cancel_epi]
  exact F.map_injective.eq_iff

def obj (M : A.Modules) : B.Modules where
  X := F.obj M.X
  mod := {
    smul := action F e γ[A.X,M.X]
    one_smul := (unit_iff F e _).mpr (ModObj.one_smul_self _ _)
    mul_smul := (assoc_iff F e _).mpr (ModObj.mul_smul_self _ _) }

theorem linear_iff (M N : A.Modules) (f : M.X ⟶ N.X) :
    (obj F e M).mod.smul ≫ F.map f = B.X ◁ F.map f ≫ (obj F e N).mod.smul ↔
      M.mod.smul ≫ f = A.X ◁ f ≫ N.mod.smul := by
  change action F e M.mod.smul ≫ _ = _ ≫ action F e N.mod.smul ↔ _
  rw [action,action,Category.assoc,← Category.assoc _ (tensor F e N.X).hom,
    action_natural,Category.assoc,← F.map_comp,← F.map_comp,cancel_epi]
  exact F.map_injective.eq_iff

def functor : A.Modules ⥤ B.Modules where
  obj := obj F e
  map {M N} f := Mod.Hom.mk' (F.map f.hom) ((linear_iff F e M N _).mpr f.isModHom.smul_hom)
  map_id M := Mod.Hom.ext (F.map_id M.X)
  map_comp f g := Mod.Hom.ext (F.map_comp f.hom g.hom)

instance : (functor F e).Faithful where
  map_injective h := Mod.Hom.ext (F.map_injective (congrArg Mod.Hom.hom h))

instance : (functor F e).Full where
  map_surjective {M N} f := by
    obtain ⟨g,h⟩ := F.map_surjective (show F.obj M.X ⟶ F.obj N.X from f.hom)
    exact ⟨Mod.Hom.mk' g ((linear_iff F e M N g).mp (by rw [h];exact f.isModHom.smul_hom)),
      Mod.Hom.ext h⟩

instance : (functor F e).EssSurj where
  mem_essImage N := by
    let X := F.objPreimage N.X
    let u : F.obj X ≅ N.X := F.objObjPreimageIso _
    let a := B.X ◁ u.hom ≫ N.mod.smul ≫ u.inv
    obtain ⟨g,h⟩ := F.map_surjective ((tensor F e X).inv ≫ a)
    have ha : action F e g = a := by rw [action,h,Iso.hom_inv_id_assoc]
    let : IsMonHom (Iso.refl B.X).hom := inferInstanceAs (IsMonHom (𝟙 B.X))
    let R : ModObj B.X (F.obj X) := ModObj.ofIso (Iso.refl B.X) u.symm
    have eq : a = R.smul := by
      change _ = (𝟙 B.X ⊗ₘ u.hom) ≫ N.mod.smul ≫ u.inv
      rw [id_tensorHom]
    let M : A.Modules := {
      X := X
      mod := {
        smul := g
        one_smul := (unit_iff F e _).mp (by rw [ha,eq]; exact R.one_smul)
        mul_smul := (assoc_iff F e _).mp (by rw [ha,eq]; exact R.mul_smul) } }
    let v : (functor F e).obj M ⟶ N := Mod.Hom.mk' u.hom (by
      change action F e g ≫ u.hom = B.X ◁ u.hom ≫ N.mod.smul
      rw [ha]
      simp [a])
    have : IsIso v := B.underlying_iso v (show IsIso u.hom by infer_instance)
    exact ⟨M,⟨asIso v⟩⟩

instance : (functor F e).IsEquivalence where

instance [F.Additive] : (functor F e).Additive where
  map_add {_X _Y f g} := Mod.Hom.ext (F.map_add (f := f.hom) (g := g.hom))

instance [F.Additive] [F.Linear ℂ] : (functor F e).Linear ℂ where
  map_smul f z := Mod.Hom.ext (F.map_smul z f.hom)

end
end WeylLib.Topo.CondensableAlgebra.Transport
