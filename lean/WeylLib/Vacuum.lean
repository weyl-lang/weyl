import WeylLib.LocalTensor

namespace WeylLib.Topo.ModuleStructure
open CategoryTheory MonoidalCategory BraidedCategory Preadditive
open CondensableAlgebra
noncomputable section
universe u
variable {C : Type u} [F : FusionCategory.{0} C] [BraidedCategory C] (A : CondensableAlgebra C)

abbrev state (M : A.Local) := Mod.regular A.X ⟶ M.obj

def liftState (M : A.Local) : state A M ≃ₗ[ℂ] (𝟙_ A.Local ⟶ M) where
  toFun := fun f => ObjectProperty.homMk f
  invFun := fun f => f.hom
  left_inv _ := rfl
  right_inv _ := rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def pair (M N : A.Local) (f : 𝟙_ A.Local ⟶ M) (g : 𝟙_ A.Local ⟶ N) :=
  (λ_ (𝟙_ A.Local)).inv ≫ (f ⊗ₘ g)

def pairs (M N : A.Local) : state A M →ₗ[ℂ] state A N →ₗ[ℂ] state A (M ⊗ N) where
  toFun f := {
    toFun := fun g => (liftState A _).symm (pair A M N (liftState A M f) (liftState A N g))
    map_add' := by intros; simp [pair,MonoidalCategory.tensorHom_def,comp_add,MonoidalPreadditive.whiskerLeft_add]
    map_smul' := by intros; simp [pair,MonoidalCategory.tensorHom_def] }
  map_add' := by
    intros
    apply LinearMap.ext
    intro g
    simp [pair,MonoidalCategory.tensorHom_def,comp_add,add_comp]
  map_smul' := by
    intros
    apply LinearMap.ext
    intro g
    simp [pair,MonoidalCategory.tensorHom_def]

def joinStates (M N : A.Local) :
    (vacuum A).obj M ⊗ (vacuum A).obj N ⟶ (vacuum A).obj (M ⊗ N) :=
  FGModuleCat.ofHom (TensorProduct.lift (pairs A M N))

def ground : 𝟙_ (FGModuleCat ℂ) ⟶ (vacuum A).obj (𝟙_ A.Local) :=
  FGModuleCat.ofHom ((LinearMap.id : ℂ →ₗ[ℂ] ℂ).smulRight (𝟙 (Mod.regular A.X)))

set_option maxHeartbeats 400000 in
instance vacuumLax : (vacuum A).LaxMonoidal :=
  Functor.LaxMonoidal.ofTensorHom (ε := ground A) (μ := joinStates A)
    (μ_natural := by
      intro X Y Z W f g
      apply ObjectProperty.hom_ext
      apply ModuleCat.MonoidalCategory.tensor_ext
      intro x y
      apply (liftState A (Y ⊗ W)).injective
      change pair A Y W (liftState A X x ≫ f) (liftState A Z y ≫ g) =
        pair A X Z (liftState A X x) (liftState A Z y) ≫ (f ⊗ₘ g)
      rw [pair,pair,Category.assoc,tensorHom_comp_tensorHom])
    (associativity := by
      intro X Y Z
      apply ObjectProperty.hom_ext
      apply ModuleCat.MonoidalCategory.tensor_ext₃'
      intro x y z
      apply (liftState A (X ⊗ (Y ⊗ Z))).injective
      let f := liftState A X x
      let g := liftState A Y y
      let h := liftState A Z z
      change pair A _ Z (pair A X Y f g) h ≫ (α_ X Y Z).hom = pair A X _ f (pair A Y Z g h)
      unfold pair
      simp only [Category.assoc,Iso.cancel_iso_inv_left]
      conv_lhs =>
        rw [← Category.id_comp h, ← tensorHom_comp_tensorHom, Category.assoc, associator_naturality,
          ← Category.assoc, unitors_inv_equal, tensorHom_id, triangle_assoc_comp_right_inv]
      conv_rhs => rw [← Category.id_comp f, ← tensorHom_comp_tensorHom]
      simp)
    (left_unitality := by
      intro X
      apply ObjectProperty.hom_ext
      apply ModuleCat.MonoidalCategory.tensor_ext
      intro z x
      apply (liftState A X).injective
      change ℂ at z
      change state A X at x
      change z • liftState A X x =
        pair A (𝟙_ A.Local) X (z • 𝟙 (𝟙_ A.Local)) (liftState A X x) ≫ (λ_ X).hom
      simp [pair,MonoidalCategory.tensorHom_def])
    (right_unitality := by
      intro X
      apply ObjectProperty.hom_ext
      apply ModuleCat.MonoidalCategory.tensor_ext
      intro x z
      apply (liftState A X).injective
      change ℂ at z
      change state A X at x
      change z • liftState A X x =
        pair A X (𝟙_ A.Local) (liftState A X x) (z • 𝟙 (𝟙_ A.Local)) ≫ (ρ_ X).hom
      simp [pair,MonoidalCategory.tensorHom_def,unitors_inv_equal])

instance vacuumLaxBraided : (vacuum A).LaxBraided where
  braided X Y := by
    apply ObjectProperty.hom_ext
    apply ModuleCat.MonoidalCategory.tensor_ext
    intro x y
    apply (liftState A (Y ⊗ X)).injective
    change pair A X Y (liftState A X x) (liftState A Y y) ≫ (β_ X Y).hom =
      pair A Y X (liftState A Y y) (liftState A X x)
    simp [pair,braiding_naturality,unitors_inv_equal]

open Functor.LaxMonoidal MonoidalPreadditive

instance vacuumAdditive : (vacuum A).Additive where
  map_add := by
    intro M N f g
    apply FGModuleCat.hom_ext
    exact map_add (vacuumMap A M.obj N.obj) f.hom g.hom

instance groundIso : IsIso (ε (vacuum A)) := by
  have := regular_simple A
  let e := (LinearMap.id : ℂ →ₗ[ℂ] ℂ).smulRight (𝟙 (Mod.regular A.X))
  have h : Function.Bijective e := by
    constructor
    · exact fun x y eq => smul_left_injective ℂ (id_ne_zero _) eq
    · intro f
      obtain ⟨z,hz⟩ := regular_scalar A f
      exact ⟨z,hz.symm⟩
  exact (LinearEquiv.ofBijective e h).toFGModuleCatIso.isIso_hom

theorem joinIso (X Y : A.Local)
    (h : A.SplitsOver X.obj (fun _ : Fin 1 => Mod.regular A.X)) :
    IsIso (μ (vacuum A) X Y) := by
  let V := vacuum A
  change IsIso (μ V X Y)
  let I := 𝟙_ A.Local
  have iso : IsIso (μ V I Y) := by
    have eq : μ V I Y = inv (ε V ▷ V.obj Y) ≫ (λ_ (V.obj Y)).hom ≫ V.map (λ_ Y).inv := by
      rw [left_unitality V Y]
      simp [I]
    rw [eq]
    infer_instance
  obtain ⟨m,_,u,v,total,_,_⟩ := h
  let p : Fin m → (X ⟶ I) := fun i => ObjectProperty.homMk (v i)
  let j : Fin m → (I ⟶ X) := fun i => ObjectProperty.homMk (u i)
  have sum : ∑ i, p i ≫ j i = 𝟙 X := by
    apply A.underlyingLocal.map_injective
    rw [Functor.map_sum,CategoryTheory.Functor.map_id]
    exact total
  refine ⟨∑ i, V.map (p i ▷ Y) ≫ inv (μ V I Y) ≫ V.map (j i) ▷ V.obj Y, ?_, ?_⟩
  · simp only [comp_sum,← μ_natural_left_assoc,IsIso.hom_inv_id_assoc,
      ← comp_whiskerRight,← Functor.map_comp,← sum_whiskerRight,← Functor.map_sum,sum,
      CategoryTheory.Functor.map_id,id_whiskerRight]
  · simp only [sum_comp,Category.assoc,μ_natural_left,IsIso.inv_hom_id_assoc,
      ← Functor.map_comp,← comp_whiskerRight,← Functor.map_sum,← sum_whiskerRight,sum,
      id_whiskerRight,CategoryTheory.Functor.map_id]

@[implicit_reducible] def vacuumBraided (closed : IsAlgClosed ℂ) (D : A.LocalSpectrum) (S : D.ModularData)
    (maximal : F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2) :
    (vacuum A).Braided := by
  letI : ∀ X Y, IsIso (μ (vacuum A) X Y) :=
    fun X Y => joinIso A X Y ((D.lagrangian_iff closed S).mp maximal X)
  letI := Functor.Monoidal.ofLaxMonoidal (vacuum A)
  exact { (inferInstance : (vacuum A).LaxBraided), (inferInstance : (vacuum A).Monoidal) with }

end
end WeylLib.Topo.ModuleStructure
