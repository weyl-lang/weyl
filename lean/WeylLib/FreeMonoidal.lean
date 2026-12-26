import WeylLib.DoubleModulesTensor

/-! The lax structure on forgetting an internal module is the quotient
map of the balanced tensor product. Its left adjoint obtains the comparison
maps by adjunction. -/
namespace WeylLib.Topo.CondensableAlgebra
open CategoryTheory MonoidalCategory CategoryTheory.Limits
open scoped MonObj
noncomputable section
universe u v
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
  (A : CondensableAlgebra C)

@[instance_reducible] def forgetLax :
    (Mod.forget (D := C) A.X).LaxMonoidal where
  ε := η[A.X]
  «μ» := A.quotient
  μ_natural_left f K := (A.quotient_right f K).symm
  μ_natural_right M f := (A.quotient_left M f).symm
  associativity := A.quotient_assoc
  left_unitality M := by
    change (λ_ M.X).hom = η[A.X] ▷ M.X ≫ A.quotient (𝟙_ A.Modules) M ≫ (λ_ M).hom.hom
    erw [A.quotient_leftUnit,ModObj.one_smul_self]
  right_unitality M := by
    change (ρ_ M.X).hom = M.X ◁ η[A.X] ≫ A.quotient M (𝟙_ A.Modules) ≫ (ρ_ M).hom.hom
    erw [A.quotient_rightUnit]
    exact (A.bimodule M).actRight_one.symm

@[instance_reducible] def freeOplax : A.free.OplaxMonoidal := by
  letI := A.forgetLax
  exact A.adjunction.leftAdjointOplaxMonoidal

def generate (X : C) : X ⟶ A.X ⊗ X := (λ_ X).inv ≫ η[A.X] ▷ X

theorem adjunction_unit (X : C) : A.adjunction.unit.app X = A.generate X := by
  change (λ_ X).inv ≫ η[A.X] ▷ X ≫ 𝟙 _ = _
  rw [Category.comp_id]
  rfl

def constrain (X Y : C) : A.freeObj (X ⊗ Y) ⟶ A.freeObj X ⊗ A.freeObj Y :=
  A.extend (X ⊗ Y) (A.freeObj X ⊗ A.freeObj Y) ((A.generate X ⊗ₘ A.generate Y) ≫ A.quotient (A.freeObj X) (A.freeObj Y))

theorem adjunction_homEquiv : A.adjunction.homEquiv = A.freeHom := by
  unfold adjunction
  rw [Adjunction.mkOfHomEquiv_homEquiv]

theorem delta (X Y : C) :
    letI := A.freeOplax
    Functor.OplaxMonoidal.δ A.free X Y = A.constrain X Y := by
  let := A.forgetLax
  let := A.freeOplax
  change (A.adjunction.homEquiv (X ⊗ Y) (A.freeObj X ⊗ A.freeObj Y)).symm
    ((A.adjunction.unit.app X ⊗ₘ A.adjunction.unit.app Y) ≫ A.quotient (A.freeObj X) (A.freeObj Y)) = _
  rw [A.adjunction_homEquiv]
  change A.extend (X ⊗ Y) (A.freeObj X ⊗ A.freeObj Y)
    ((A.adjunction.unit.app X ⊗ₘ A.adjunction.unit.app Y) ≫ A.quotient (A.freeObj X) (A.freeObj Y)) = _
  rw [A.adjunction_unit,A.adjunction_unit]
  rfl

theorem left_generated (X : C) :
    A.X ◁ A.generate X ≫ (A.freeObj X).mod.smul = 𝟙 (A.X ⊗ X) := by
  have eqn := (A.freeHom X (A.freeObj X)).left_inv (𝟙 _)
  have e := congrArg CategoryTheory.Mod.Hom.hom eqn
  change A.X ◁ ((λ_ X).inv ≫ η[A.X] ▷ X ≫ 𝟙 _) ≫ (A.freeObj X).mod.smul = _ at e
  rw [Category.comp_id] at e
  exact e

variable (M : A.Modules) (Y : C)

def absorb : M.X ⊗ (A.X ⊗ Y) ⟶ M.X ⊗ Y :=
  (α_ M.X A.X Y).inv ≫ A.rightAction M ▷ Y

def insertUnit : M.X ⊗ Y ⟶ (M ⊗ A.freeObj Y).X :=
  M.X ◁ A.generate Y ≫ A.quotient M (A.freeObj Y)

theorem absorb_balanced :
    A.rightAction M ▷ (A.X ⊗ Y) ≫ A.absorb M Y =
      (α_ M.X A.X (A.X ⊗ Y)).hom ≫ M.X ◁ (A.freeObj Y).mod.smul ≫ A.absorb M Y := by
  have a : A.rightAction M ▷ A.X ≫ A.rightAction M =
      (α_ M.X A.X A.X).hom ≫ M.X ◁ μ[A.X] ≫ A.rightAction M := by
    erw [← cancel_epi (α_ M.X A.X A.X).inv,Iso.inv_hom_id_assoc]
    exact (A.bimodule M).right_assoc.symm
  change A.rightAction M ▷ (A.X ⊗ Y) ≫ A.absorb M Y =
    (α_ M.X A.X (A.X ⊗ Y)).hom ≫ M.X ◁ ((α_ A.X A.X Y).inv ≫ μ[A.X] ▷ Y) ≫ A.absorb M Y
  unfold absorb
  erw [associator_inv_naturality_left_assoc,← comp_whiskerRight,a,
    whiskerLeft_comp,Category.assoc _ (M.X ◁ μ[A.X] ▷ Y),associator_inv_naturality_middle_assoc,
    ← comp_whiskerRight]
  monoidal

theorem generate_absorb :
    M.X ◁ A.generate Y ≫ A.absorb M Y = 𝟙 (M.X ⊗ Y) := by
  have a : M.X ◁ η[A.X] ≫ A.rightAction M = (ρ_ M.X).hom :=
    (A.bimodule M).actRight_one
  unfold generate absorb
  erw [whiskerLeft_comp,Category.assoc,associator_inv_naturality_middle_assoc,
    ← comp_whiskerRight,a]
  monoidal

theorem absorb_insert :
    A.absorb M Y ≫ A.insertUnit M Y = A.quotient M (A.freeObj Y) := by
  have b : A.rightAction M ▷ (A.X ⊗ Y) ≫ A.quotient M (A.freeObj Y) =
      (α_ M.X A.X (A.X ⊗ Y)).hom ≫ M.X ◁ (A.freeObj Y).mod.smul ≫ A.quotient M (A.freeObj Y) := by
    exact A.balance (A.bimodule M) (A.bimodule (A.freeObj Y))
  unfold absorb insertUnit
  erw [Category.assoc,← whisker_exchange_assoc,b,associator_naturality_right_assoc,
    Iso.inv_hom_id_assoc,← whiskerLeft_comp_assoc,A.left_generated,whiskerLeft_id,Category.id_comp]

theorem insertUnit_iso : IsIso (A.insertUnit M Y) := by
  obtain ⟨inv,hi,_⟩ := A.relative_universal M (A.freeObj Y) (A.absorb M Y)
    (A.absorb_balanced M Y)
  exact ⟨inv,by
    unfold insertUnit
    erw [Category.assoc,hi,A.generate_absorb],by
    apply coequalizer.hom_ext
    change A.quotient M (A.freeObj Y) ≫ inv ≫ A.insertUnit M Y = A.quotient M (A.freeObj Y) ≫ 𝟙 _
    erw [← Category.assoc,hi,A.absorb_insert,Category.comp_id]
    ⟩

theorem underlying_iso {M N : A.Modules} (f : M ⟶ N) (hf : IsIso f.hom) : IsIso f := by
  let g : N ⟶ M := Mod.Hom.mk' (inv f.hom) (by
    have eqn : M.mod.smul ≫ f.hom = A.X ◁ f.hom ≫ N.mod.smul := f.isModHom.smul_hom
    change N.mod.smul ≫ inv f.hom = A.X ◁ inv f.hom ≫ M.mod.smul
    rw [← cancel_mono f.hom,Category.assoc,IsIso.inv_hom_id,Category.comp_id,
      Category.assoc,eqn,← whiskerLeft_comp_assoc,IsIso.inv_hom_id,
      whiskerLeft_id,Category.id_comp])
  exact ⟨g,Mod.Hom.ext (IsIso.hom_inv_id f.hom),Mod.Hom.ext (IsIso.inv_hom_id f.hom)⟩

theorem left_quotient (M N : A.Modules) :
    A.X ◁ A.quotient M N ≫ (M ⊗ N).mod.smul =
      (α_ A.X M.X N.X).inv ≫ M.mod.smul ▷ N.X ≫ A.quotient M N :=
  A.leftπ (A.bimodule M) (A.bimodule N)

theorem constrain_eq (X Y : C) : (A.constrain X Y).hom =
    (α_ A.X X Y).inv ≫ A.insertUnit (A.freeObj X) Y := by
  change A.X ◁ ((A.generate X ⊗ₘ A.generate Y) ≫ A.quotient (A.freeObj X) (A.freeObj Y)) ≫
    (A.freeObj X ⊗ A.freeObj Y).mod.smul = _
  unfold insertUnit
  erw [whiskerLeft_comp,Category.assoc,A.left_quotient,tensorHom_def',
    whiskerLeft_comp,Category.assoc,associator_inv_naturality_middle_assoc,
    associator_inv_naturality_right_assoc,← comp_whiskerRight_assoc,A.left_generated,
    id_whiskerRight,Category.id_comp]

theorem comparison_iso (X Y : C) : IsIso (A.constrain X Y) := by
  have : IsIso (A.constrain X Y).hom := by
    rw [A.constrain_eq]
    have := A.insertUnit_iso (A.freeObj X) Y
    infer_instance
  exact A.underlying_iso _ this

theorem unit_iso :
    letI := A.freeOplax
    IsIso (Functor.OplaxMonoidal.η A.free) := by
  let := A.freeOplax
  apply A.underlying_iso
  change IsIso ((A.adjunction.homEquiv (𝟙_ C) (𝟙_ A.Modules)).symm η[A.X]).hom
  rw [A.adjunction_homEquiv]
  change IsIso (A.X ◁ η[A.X] ≫ μ[A.X])
  rw [MonObj.mul_one]
  infer_instance

/-- Induction is strong monoidal for the coequalizer product on modules. -/
@[instance_reducible] def freeMonoidal : A.free.Monoidal := by
  letI := A.freeOplax
  letI := A.unit_iso
  letI : ∀ X Y, IsIso (Functor.OplaxMonoidal.δ A.free X Y) := fun X Y => by
    rw [A.delta]
    exact A.comparison_iso X Y
  exact Functor.Monoidal.ofOplaxMonoidal A.free

end
end WeylLib.Topo.CondensableAlgebra
