import WeylLib.CondensableTransport

/-! The balanced quotient is preserved by a braided equivalence. -/
namespace WeylLib.Topo.CondensableAlgebra.Transport
open CategoryTheory MonoidalCategory BraidedCategory Limits
open scoped MonObj
open Functor.LaxMonoidal Functor.Monoidal
noncomputable section
universe v u
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C]
  {A B : CondensableAlgebra C} (F : C ⥤ C) [F.Braided] [F.IsEquivalence]
  (e : Mon.mk B.X ≅ F.mapMon.obj (Mon.mk A.X))



theorem right (M : A.Modules) :
    B.rightAction ((functor F e).obj M) =
      F.obj M.X ◁ (base F e).hom ≫ «μ» F M.X A.X ≫ F.map (A.rightAction M) := by
  change (β_ (F.obj M.X) B.X).hom ≫ action F e M.mod.smul = _
  rw [action,tensor_hom,Category.assoc,← braiding_naturality_right_assoc,
    rightAction,F.map_comp,Functor.LaxBraided.braided_assoc]

def middle (X Y : C) : (F.obj X ⊗ B.X) ⊗ F.obj Y ⟶ F.obj ((X ⊗ A.X) ⊗ Y) :=
  (F.obj X ◁ (base F e).hom) ▷ F.obj Y ≫ «μ» F X A.X ▷ F.obj Y ≫ «μ» F _ _

instance (X Y : C) : IsIso (middle F e X Y) := by unfold middle; infer_instance

variable (M N : A.Modules)

@[reassoc]
theorem move_right :
    B.rightAction ((functor F e).obj M) ▷ F.obj N.X ≫ «μ» F M.X N.X =
      middle F e M.X N.X ≫ F.map (A.rightAction M ▷ N.X) := by
  erw [right,comp_whiskerRight,comp_whiskerRight,Category.assoc,Category.assoc,
    μ_natural_left,middle,Category.assoc,Category.assoc]
  rfl

@[reassoc]
theorem move_left :
    (α_ (F.obj M.X) B.X (F.obj N.X)).hom ≫ F.obj M.X ◁ ((functor F e).obj N).mod.smul ≫ «μ» F M.X N.X =
      middle F e M.X N.X ≫ F.map ((α_ M.X A.X N.X).hom ≫ M.X ◁ N.mod.smul) := by
  change _ ≫ F.obj M.X ◁ action F e N.mod.smul ≫ _ = _
  rw [action,tensor_hom,whiskerLeft_comp,whiskerLeft_comp,Category.assoc,Category.assoc,
    μ_natural_right,middle,F.map_comp,Category.assoc,Category.assoc,
    associativity_assoc,associator_naturality_middle_assoc]

def comparison : ((functor F e).obj M).X ⊗ ((functor F e).obj N).X ⟶ ((functor F e).obj (M ⊗ N)).X :=
  «μ» F M.X N.X ≫ F.map (A.quotient M N)

theorem balanced :
    B.rightAction ((functor F e).obj M) ▷ ((functor F e).obj N).X ≫ comparison F e M N =
    (α_ _ _ _).hom ≫ ((functor F e).obj M).X ◁ ((functor F e).obj N).mod.smul ≫ comparison F e M N := by
  have h : A.rightAction M ▷ N.X ≫ A.quotient M N =
      ((α_ _ _ _).hom ≫ M.X ◁ N.mod.smul) ≫ A.quotient M N := coequalizer.condition _ _
  unfold comparison
  erw [← Category.assoc,move_right,Category.assoc,← Category.assoc _ («μ» F M.X N.X),← Category.assoc (α_ _ _ _).hom,move_left,Category.assoc (middle F e M.X N.X),← F.map_comp,← F.map_comp,h]
  rfl

def descend : ((functor F e).obj M ⊗ (functor F e).obj N).X ⟶ ((functor F e).obj (M ⊗ N)).X :=
  coequalizer.desc (comparison F e M N) (by erw [Category.assoc]; exact balanced F e M N)

@[reassoc]
theorem factor :
    B.quotient ((functor F e).obj M) ((functor F e).obj N) ≫ descend F e M N = comparison F e M N :=
  coequalizer.π_desc _ _

/-- Reflection of balancing by the fully faithful underlying functor. -/
theorem lift_factor {Z : C} (q : F.obj M.X ⊗ F.obj N.X ⟶ F.obj Z)
    (h : B.rightAction ((functor F e).obj M) ▷ F.obj N.X ≫ q =
      (α_ _ _ _).hom ≫ F.obj M.X ◁ ((functor F e).obj N).mod.smul ≫ q) :
    ∃ f : (M ⊗ N).X ⟶ Z, comparison F e M N ≫ F.map f = q := by
  obtain ⟨t,ht⟩ := F.map_surjective ((μIso F M.X N.X).inv ≫ q)
  have eq : «μ» F M.X N.X ≫ F.map t = q := by
    rw [ht]
    exact (μIso F _ _).hom_inv_id_assoc _
  erw [← eq,← Category.assoc,move_right,Category.assoc,← Category.assoc _ («μ» F M.X N.X),← Category.assoc (α_ _ _ _).hom,move_left,Category.assoc (middle F e M.X N.X),← F.map_comp,← F.map_comp] at h
  have h := (cancel_epi (middle F e M.X N.X)).mp h
  obtain ⟨f,hf,_⟩ := A.relative_universal M N t (by
    rw [← Category.assoc]
    exact F.map_injective h)
  exact ⟨f,by unfold comparison; erw [Category.assoc,← F.map_comp,hf,eq]⟩

theorem quotient_epi {D : CondensableAlgebra C} (U V : D.Modules) : Epi (D.quotient U V) :=
  ⟨fun _ _ h => coequalizer.hom_ext h⟩

instance : IsIso (descend F e M N) := by
  let Q := B.quotient ((functor F e).obj M) ((functor F e).obj N)
  let Z := F.objPreimage ((functor F e).obj M ⊗ (functor F e).obj N).X
  let u : F.obj Z ≅ ((functor F e).obj M ⊗ (functor F e).obj N).X := F.objObjPreimageIso _
  obtain ⟨f,hf⟩ := lift_factor F e M N (Q ≫ u.inv) (by
    have h : B.rightAction ((functor F e).obj M) ▷ ((functor F e).obj N).X ≫ Q =
      ((α_ _ _ _).hom ≫ ((functor F e).obj M).X ◁ ((functor F e).obj N).mod.smul) ≫ Q := coequalizer.condition _ _
    exact (Category.assoc _ _ _).symm.trans ((congrArg (· ≫ u.inv) h).trans (by
      erw [Category.assoc,Category.assoc]; rfl)))
  let v := F.map f ≫ u.hom
  have t : comparison F e M N ≫ v = Q := by
    unfold v
    erw [← Category.assoc,hf,Category.assoc,Iso.inv_hom_id,Category.comp_id]
  have : Epi Q := quotient_epi _ _
  have : Epi (comparison F e M N) := by
    let _ := quotient_epi M N
    unfold comparison
    exact epi_comp («μ» F M.X N.X) (F.map (A.quotient M N))
  refine ⟨v,(cancel_epi Q).mp ?_,(cancel_epi (comparison F e M N)).mp ?_⟩
  · unfold Q
    erw [← Category.assoc,factor,t,Category.comp_id]
  · erw [← Category.assoc,t,Category.comp_id]
    exact factor F e M N

theorem linear :
    ((functor F e).obj M ⊗ (functor F e).obj N).mod.smul ≫ descend F e M N =
      B.X ◁ descend F e M N ≫ ((functor F e).obj (M ⊗ N)).mod.smul := by
  let _ := quotient_epi ((functor F e).obj M) ((functor F e).obj N)
  let _ := map_epi (tensorLeft B.X) (B.quotient ((functor F e).obj M) ((functor F e).obj N))
  apply (cancel_epi ((tensorLeft B.X).map (B.quotient ((functor F e).obj M) ((functor F e).obj N)))).mp
  change B.X ◁ B.quotient _ _ ≫ _ = B.X ◁ B.quotient _ _ ≫ _
  erw [← Category.assoc,B.left_quotient,Category.assoc,Category.assoc,factor,
    ← whiskerLeft_comp_assoc,factor]
  change (α_ B.X (F.obj M.X) (F.obj N.X)).inv ≫ action F e M.mod.smul ▷ F.obj N.X ≫
      «μ» F M.X N.X ≫ F.map (A.quotient M N) =
    B.X ◁ («μ» F M.X N.X ≫ F.map (A.quotient M N)) ≫ action F e (M ⊗ N).mod.smul
  erw [action,action,comp_whiskerRight,Category.assoc,μ_natural_left_assoc,
    whiskerLeft_comp,Category.assoc,action_natural_assoc,← F.map_comp (A.X ◁ A.quotient M N),A.left_quotient,
    F.map_comp,F.map_comp,tensor_hom,tensor_hom,comp_whiskerRight,
    Category.assoc,Category.assoc,whisker_exchange_assoc,associativity_inv_assoc,
    associator_inv_naturality_left_assoc]

def tensorIso : (functor F e).obj M ⊗ (functor F e).obj N ≅ (functor F e).obj (M ⊗ N) :=
  let f : (functor F e).obj M ⊗ (functor F e).obj N ⟶ (functor F e).obj (M ⊗ N) := Mod.Hom.mk' _ (linear F e M N)
  letI := B.underlying_iso f (show IsIso (descend F e M N) from inferInstance)
  asIso f

end
end WeylLib.Topo.CondensableAlgebra.Transport
