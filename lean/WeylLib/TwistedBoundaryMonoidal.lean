import WeylLib.TwistedBoundary
import WeylLib.FreeMonoidal

/-! The balanced tensor comparison for the electric boundary as an
isomorphism of modules. Its pentagon and triangles give a strong
monoidal functor with the actual relative product as target. -/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
open scoped WeylLib.Topo.CondensableAlgebra
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}

local instance : MonoidalCategory (Modules ω) :=
  CondensableAlgebra.moduleMonoidal (algebra ω).toCondensableAlgebra

private theorem epi (M N : Modules ω) : Epi ((algebra ω).quotient M N) :=
  ⟨fun _ _ h => Limits.coequalizer.hom_ext h⟩

theorem tensor_comparison (V W : Graded ω) :
    ∃ e : induced V ⊗ induced W ≅ induced (V ⊗ W),
      (algebra ω).quotient (induced V) (induced W) ≫ e.hom.hom = q V W := by
  let A := (algebra ω).toCondensableAlgebra
  obtain ⟨e,he⟩ := relative V W
  let M := induced V
  let N := induced W
  let f : M ⊗ N ⟶ induced (V ⊗ W) := Mod.Hom.mk' e.hom (by
    let _ := epi M N
    let _ := CondensableAlgebra.map_epi (tensorLeft A.X) (A.quotient M N)
    apply (cancel_epi ((tensorLeft A.X).map (A.quotient M N))).mp
    change A.X ◁ A.quotient M N ≫ (M ⊗ N).mod.smul ≫ e.hom =
      A.X ◁ A.quotient M N ≫ A.X ◁ e.hom ≫ action (V ⊗ W)
    erw [← Category.assoc,A.left_quotient,Category.assoc,Category.assoc,he,
      ← whiskerLeft_comp_assoc,he,module_action,Iso.inv_hom_id_assoc]
    rfl)
  let _ : IsIso f := A.underlying_iso f (show IsIso e.hom by infer_instance)
  exact ⟨asIso f,he⟩

def comparison (V W : Graded ω) := (tensor_comparison V W).choose

theorem factor (V W : Graded ω) :
    (algebra ω).quotient (induced V) (induced W) ≫ (comparison V W).hom.hom = q V W :=
  (tensor_comparison V W).choose_spec

theorem factor_assoc (V W : Graded ω) {Y : TwistedDouble ω} (g : obj (V ⊗ W) ⟶ Y) :
    (algebra ω).quotient (induced V) (induced W) ≫ (comparison V W).hom.hom ≫ g =
      q V W ≫ g :=
  (Category.assoc _ _ _).symm.trans (congrArg (· ≫ g) (factor V W))

private theorem post {C : Type*} [Category C] {X Y Z U W : C}
    {f : X ⟶ Y} {g : Y ⟶ Z} {p : X ⟶ U} {r : U ⟶ Z}
    (e : f ≫ g = p ≫ r) (k : Z ⟶ W) : f ≫ g ≫ k = p ≫ r ≫ k := by
  rw [← Category.assoc,e,Category.assoc]

private theorem post₃ {C : Type*} [Category C] {X Y Z U V W P : C}
    {f : X ⟶ Y} {g : Y ⟶ Z} {h : Z ⟶ W} {p : X ⟶ U} {r : U ⟶ V} {s : V ⟶ W}
    (e : f ≫ g ≫ h = p ≫ r ≫ s) (k : W ⟶ P) :
    f ≫ g ≫ h ≫ k = p ≫ r ≫ s ≫ k := by
  simpa only [Category.assoc] using congrArg (· ≫ k) e

set_option maxHeartbeats 900000 in
def core (ω : Twist G) : (induce ω).CoreMonoidal where
  εIso := Iso.refl _
  μIso := comparison
  μIso_hom_natural_left {U V} f W := by
    let A := (algebra ω).toCondensableAlgebra
    apply Mod.Hom.ext
    let _ := epi (induced U) (induced W)
    apply (cancel_epi (A.quotient (induced U) (induced W))).mp
    change A.quotient _ _ ≫ (map f ▷ induced W).hom ≫ (comparison V W).hom.hom =
      A.quotient _ _ ≫ (comparison U W).hom.hom ≫ (map (f ▷ W)).hom
    have t := post (A.quotient_right (map f) (induced W)) (comparison V W).hom.hom
    refine t.trans ?_
    refine (congrArg ((map f).hom ▷ (obj W) ≫ ·) (factor V W)).trans ?_
    refine Eq.trans ?_ (factor_assoc U W (map (f ▷ W)).hom).symm
    have h := natural f (𝟙 W)
    have e : map (𝟙 W) = 𝟙 (induced W) := (induce ω).map_id W
    rw [e] at h
    simp only [Mod.id_hom',tensorHom_id] at h
    exact h
  μIso_hom_natural_right {U V} W f := by
    let A := (algebra ω).toCondensableAlgebra
    apply Mod.Hom.ext
    let _ := epi (induced W) (induced U)
    apply (cancel_epi (A.quotient (induced W) (induced U))).mp
    change A.quotient _ _ ≫ (induced W ◁ map f).hom ≫ (comparison W V).hom.hom =
      A.quotient _ _ ≫ (comparison W U).hom.hom ≫ (map (W ◁ f)).hom
    have t := post (A.quotient_left (induced W) (map f)) (comparison W V).hom.hom
    refine t.trans ?_
    refine (congrArg (obj W ◁ (map f).hom ≫ ·) (factor W V)).trans ?_
    refine Eq.trans ?_ (factor_assoc W U (map (W ◁ f)).hom).symm
    have h := natural (𝟙 W) f
    have e : map (𝟙 W) = 𝟙 (induced W) := (induce ω).map_id W
    rw [e] at h
    simp only [Mod.id_hom',id_tensorHom] at h
    exact h
  associativity U V W := by
    let A := (algebra ω).toCondensableAlgebra
    let M := induced U
    let N := induced V
    let K := induced W
    apply Mod.Hom.ext
    let _ := epi (M ⊗ N) K
    let _ := epi M N
    let _ := CondensableAlgebra.map_epi (tensorRight K.X) (A.quotient M N)
    apply (cancel_epi (A.quotient (M ⊗ N) K)).mp
    apply (cancel_epi ((tensorRight K.X).map (A.quotient M N))).mp
    change A.quotient M N ▷ K.X ≫ A.quotient (M ⊗ N) K ≫
      ((comparison U V).hom ▷ K).hom ≫ (comparison (U ⊗ V) W).hom.hom ≫
      (map (α_ U V W).hom).hom =
      A.quotient M N ▷ K.X ≫ A.quotient (M ⊗ N) K ≫
      (α_ M N K).hom.hom ≫ (M ◁ (comparison V W).hom).hom ≫ (comparison U (V ⊗ W)).hom.hom
    have left := post (A.quotient_right (comparison U V).hom K)
      ((comparison (U ⊗ V) W).hom.hom ≫ (map (α_ U V W).hom).hom)
    have right := post₃ (A.quotient_assoc M N K) ((M ◁ (comparison V W).hom).hom ≫
      (comparison U (V ⊗ W)).hom.hom)
    refine (congrArg (A.quotient M N ▷ K.X ≫ ·) left).trans (Eq.trans ?_ right.symm)
    have middle := post (A.quotient_left M (comparison V W).hom) (comparison U (V ⊗ W)).hom.hom
    erw [← comp_whiskerRight_assoc,middle]
    erw [factor U V,factor_assoc (U ⊗ V) W,factor U (V ⊗ W),
      ← whiskerLeft_comp_assoc,factor V W]
    exact Electric.associativity U V W
  left_unitality V := by
    let A := (algebra ω).toCondensableAlgebra
    change (λ_ (induced V)).hom = 𝟙 (𝟙_ (Modules ω)) ▷ induced V ≫ _
    erw [id_whiskerRight,Category.id_comp]
    apply Mod.Hom.ext
    let _ := epi (𝟙_ A.Modules) (induced V)
    apply (cancel_epi (A.quotient (𝟙_ A.Modules) (induced V))).mp
    exact (A.quotient_leftUnit (induced V)).trans ((left_unit V).symm.trans
      (factor_assoc (𝟙_ (Graded ω)) V (map (λ_ V).hom).hom).symm)
  right_unitality V := by
    let A := (algebra ω).toCondensableAlgebra
    change (ρ_ (induced V)).hom = induced V ◁ 𝟙 (𝟙_ (Modules ω)) ≫ _
    erw [whiskerLeft_id,Category.id_comp]
    apply Mod.Hom.ext
    let _ := epi (induced V) (𝟙_ A.Modules)
    apply (cancel_epi (A.quotient (induced V) (𝟙_ A.Modules))).mp
    exact (A.quotient_rightUnit (induced V)).trans ((right_unit V).symm.trans
      (factor_assoc V (𝟙_ (Graded ω)) (map (ρ_ V).hom).hom).symm)

variable {I : Type}

def Concrete (X : I → TwistedDouble ω) (branch : I → G → ℕ) (fusion : G → G → G → ℕ) : Prop :=
    Boundary X branch fusion ∧ Nonempty (induce ω).Monoidal ∧
    (∀ g, (algebra ω).weight (induced (line ω g)) = 1) ∧
    ∀ g h k, Module.finrank ℂ (induced (line ω g) ⊗ induced (line ω h) ⟶ induced (line ω k)) =
      fusion g h k

theorem Boundary.concrete {X : I → TwistedDouble ω} {branch : I → G → ℕ} {fusion : G → G → G → ℕ}
    (b : Boundary X branch fusion) : Concrete X branch fusion := by
  refine ⟨b,⟨(core ω).toMonoidal⟩,?_,?_⟩
  · intro g
    change (Fintype.card (Unit × G) : ℝ) / Fintype.card (Unit × G) = 1
    exact div_self (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  · intro g h k
    let F := induce ω
    let e : (line ω g ⊗ line ω h ⟶ line ω k) ≃ₗ[ℂ]
        (induced (line ω g ⊗ line ω h) ⟶ induced (line ω k)) :=
      LinearEquiv.ofBijective (F.mapLinearMap ℂ) ⟨F.map_injective,F.map_surjective⟩
    exact (Linear.homCongr ℂ (comparison (line ω g) (line ω h)) (Iso.refl _)).finrank_eq.trans
      (e.finrank_eq.symm.trans (b.product g h k))

end
end WeylLib.Cohomology.TwistedDouble.Electric
