import WeylLib.Condensation
import WeylLib.Topo

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory
open WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct

universe v u
variable {C : Type u} [F : FusionCategory.{v} C]

structure Fiber (R : C) where
  generates : ∀ i, 0 < Module.finrank ℂ (R ⟶ F.representative i)
  vac : R ⟶ 𝟙_ C
  vac_ne : vac ≠ 0
  tensor : ∀ X Y : C, ((R ⟶ X) ⊗[ℂ] (R ⟶ Y)) ≃ₗ[ℂ] (R ⟶ X ⊗ Y)
  left : ∀ {X Y Z : C} (x : R ⟶ X) (y : R ⟶ Y) (f : X ⟶ Z),
    tensor X Y (x ⊗ₜ[ℂ] y) ≫ (f ▷ Y) = tensor Z Y ((x ≫ f) ⊗ₜ[ℂ] y)
  right : ∀ {X Y Z : C} (x : R ⟶ X) (y : R ⟶ Y) (f : Y ⟶ Z),
    tensor X Y (x ⊗ₜ[ℂ] y) ≫ (X ◁ f) = tensor X Z (x ⊗ₜ[ℂ] (y ≫ f))
  assoc : ∀ {X Y Z : C} (x : R ⟶ X) (y : R ⟶ Y) (z : R ⟶ Z),
    tensor (X ⊗ Y) Z (tensor X Y (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z) ≫ (α_ X Y Z).hom =
      tensor X (Y ⊗ Z) (x ⊗ₜ[ℂ] tensor Y Z (y ⊗ₜ[ℂ] z))
  unit_left : ∀ {X : C} (x : R ⟶ X), tensor _ X (vac ⊗ₜ[ℂ] x) ≫ (λ_ X).hom = x
  unit_right : ∀ {X : C} (x : R ⟶ X), tensor X _ (x ⊗ₜ[ℂ] vac) ≫ (ρ_ X).hom = x

namespace Fiber

variable {R : C} (D : Fiber R)
attribute [local instance] FusionCategory.homFinite

include D in
theorem regular : FusionCategory.Regular R where
  generates := D.generates
  tensor X Y := by rw [← (D.tensor X Y).finrank_eq,Module.finrank_tensorProduct]

include D in
theorem test {X Y : C} {f g : X ⟶ Y} (h : ∀ x : R ⟶ X, x ≫ f = x ≫ g) : f = g := by
  obtain ⟨n,k,⟨iso⟩⟩ := F.decompose X
  apply (cancel_epi iso.inv).mp
  apply biproduct.hom_ext'
  intro i
  let := F.simple (k i)
  obtain ⟨q,hq⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (D.generates (k i))
  have := epi_of_ne_zero_to_simple hq
  apply (cancel_epi q).mp
  simpa only [Category.assoc] using h (q ≫ biproduct.ι (fun j => F.representative (k j)) i ≫ iso.inv)

theorem tensor_induction {X Y : C} (P : (R ⟶ X ⊗ Y) → Prop)
    (pure : ∀ x y, P (D.tensor X Y (x ⊗ₜ[ℂ] y)))
    (add : ∀ a b, P a → P b → P (a+b)) (p : R ⟶ X ⊗ Y) : P p := by
  obtain ⟨z,rfl⟩ := (D.tensor X Y).surjective p
  induction z using TensorProduct.inductionOn with
  | tmul x y => exact pure x y
  | add a b ha hb => rw [map_add]; exact add _ _ ha hb

theorem test_pair {X Y Z : C} {f g : X ⊗ Y ⟶ Z}
    (h : ∀ x y, D.tensor X Y (x ⊗ₜ[ℂ] y) ≫ f = D.tensor X Y (x ⊗ₜ[ℂ] y) ≫ g) :
    f = g := by
  apply D.test
  exact D.tensor_induction (fun p => p ≫ f = p ≫ g) h
    (fun a b ha hb => by simp [ha,hb])

end Fiber

variable {G : Type*} [Group G] [Fintype G] [DecidableEq G] {H : Subgroup G}
  [Fintype H] {ω : H → H → ℂˣ} {K : Type*} [Fintype K] {rep : K → G}
  {R : C} [BraidedCategory C]

structure ChannelModel (D : Fiber R) (H : Subgroup G) [Fintype H] (ω : H → H → ℂˣ)
    (rep : K → G) where
  X : C
  size : Module.finrank ℂ (R ⟶ R) = Fintype.card G ^ 2
  coord : (R ⟶ X) ≃ₗ[ℂ] channelSpace H ω
  pair : (R ⟶ X ⊗ X) →ₗ[ℂ] (LocalOp H ⊗[ℂ] LocalOp H)
  inj : Function.Injective pair
  pure : ∀ x y, pair (D.tensor X X (x ⊗ₜ[ℂ] y)) = (coord x).val ⊗ₜ[ℂ] (coord y).val
  unit : 𝟙_ C ⟶ X
  prod : X ⊗ X ⟶ X
  sectionMap : X ⟶ X ⊗ X
  unit_eval : (coord (D.vac ≫ unit)).val = 1
  prod_eval : ∀ x y, (coord (D.tensor X X (x ⊗ₜ[ℂ] y) ≫ prod)).val =
    (coord x).val * (coord y).val
  section_eval : ∀ x, pair (x ≫ sectionMap) = split H ω rep (coord x).val
  braid : ∀ x y, pair (D.tensor X X (x ⊗ₜ[ℂ] y) ≫ (β_ X X).hom) =
    ∑ a : G, flux H a (coord y).val ⊗ₜ[ℂ] rightAction H a (coord x).val
  neutral : ∀ f : 𝟙_ C ⟶ X, flux H 1 (coord (D.vac ≫ f)).val = (coord (D.vac ≫ f)).val
  invariant : ∀ (f : 𝟙_ C ⟶ X) (t : G),
    rightAction H t (coord (D.vac ≫ f)).val = (coord (D.vac ≫ f)).val

namespace ChannelModel

variable {D : Fiber R} (M : ChannelModel D H ω rep)

theorem mult (p : R ⟶ M.X ⊗ M.X) :
    (M.coord (p ≫ M.prod)).val = multiply H (M.pair p) := by
  induction p using D.tensor_induction with
  | pure x y => rw [M.pure,M.prod_eval]; rfl
  | add a b ha hb => simp [ha,hb]

theorem coord_ext {x y : R ⟶ M.X} (h : (M.coord x).val = (M.coord y).val) : x = y :=
  M.coord.injective (Subtype.ext h)

omit [BraidedCategory C] in
theorem vac_span (u : R ⟶ 𝟙_ C) : ∃ z : ℂ, z • D.vac = u := by
  have h := D.regular.dimension (𝟙_ C)
  rw [F.dim_unit] at h
  have rank : Module.finrank ℂ (R ⟶ 𝟙_ C) = 1 := by exact_mod_cast h
  exact (finrank_eq_one_iff_of_ne_zero' (K := ℂ) _ D.vac_ne).mp rank u

theorem unit_left : (M.unit ▷ M.X) ≫ M.prod = (λ_ M.X).hom := by
  apply D.test_pair
  intro u x
  have e : D.tensor _ _ (D.vac ⊗ₜ[ℂ] x) ≫ (M.unit ▷ M.X) ≫ M.prod =
      D.tensor _ _ (D.vac ⊗ₜ[ℂ] x) ≫ (λ_ M.X).hom := by
    rw [← Category.assoc,D.left,D.unit_left]
    apply M.coord_ext
    rw [M.prod_eval,M.unit_eval,one_mul]
  obtain ⟨z,rfl⟩ := vac_span (D := D) u
  rw [← TensorProduct.smul_tmul',map_smul,Linear.smul_comp,Linear.smul_comp,e]

theorem unit_right : (M.X ◁ M.unit) ≫ M.prod = (ρ_ M.X).hom := by
  apply D.test_pair
  intro x u
  obtain ⟨z,rfl⟩ := vac_span (D := D) u
  rw [TensorProduct.tmul_smul,map_smul,Linear.smul_comp,Linear.smul_comp,
    ← Category.assoc,D.right,D.unit_right]
  apply congrArg (z • ·)
  apply M.coord_ext
  rw [M.prod_eval,M.unit_eval,mul_one]

theorem associative :
    (M.prod ▷ M.X) ≫ M.prod = (α_ M.X M.X M.X).hom ≫ (M.X ◁ M.prod) ≫ M.prod := by
  apply D.test_pair
  intro p z
  induction p using D.tensor_induction with
  | add a b ha hb => simp [TensorProduct.add_tmul,ha,hb]
  | pure x y =>
    rw [← Category.assoc,D.left,← Category.assoc _ (α_ _ _ _).hom,D.assoc,
      ← Category.assoc _ (_ ◁ _),D.right]
    apply M.coord_ext
    rw [M.prod_eval,M.prod_eval,M.prod_eval,M.prod_eval,mul_assoc]

theorem tensor_left (x : R ⟶ M.X) (p : R ⟶ M.X ⊗ M.X) :
    M.pair (D.tensor _ _ (x ⊗ₜ[ℂ] p) ≫ (α_ M.X M.X M.X).inv ≫ (M.prod ▷ M.X)) =
      ((M.coord x).val ⊗ₜ[ℂ] (1 : LocalOp H)) * M.pair p := by
  induction p using D.tensor_induction with
  | add a b ha hb => simp [TensorProduct.tmul_add,ha,hb,mul_add]
  | pure y z =>
    rw [← D.assoc,Category.assoc,Iso.hom_inv_id_assoc,D.left,M.pure,M.pure,
      M.prod_eval,Algebra.TensorProduct.tmul_mul_tmul,one_mul]

theorem tensor_right (p : R ⟶ M.X ⊗ M.X) (z : R ⟶ M.X) :
    M.pair (D.tensor _ _ (p ⊗ₜ[ℂ] z) ≫ (α_ M.X M.X M.X).hom ≫ (M.X ◁ M.prod)) =
      M.pair p * ((1 : LocalOp H) ⊗ₜ[ℂ] (M.coord z).val) := by
  induction p using D.tensor_induction with
  | add a b ha hb => simp [TensorProduct.add_tmul,ha,hb,add_mul]
  | pure x y =>
    rw [← Category.assoc,D.assoc,D.right,M.pure,M.pure,M.prod_eval,
      Algebra.TensorProduct.tmul_mul_tmul,mul_one]

variable (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
  (norm : ∀ x, ω 1 x = 1)
  (cosets : Function.Bijective (fun p : K × H => rep p.1 * p.2.val))

include c in
theorem braided : (β_ M.X M.X).hom ≫ M.prod = M.prod := by
  apply D.test_pair
  intro x y
  apply M.coord_ext
  rw [← Category.assoc,M.mult,M.braid,map_sum,M.prod_eval]
  have total : ∑ a : G, flux H a (M.coord y).val = (M.coord y).val := by
    ext p q
    simp [Matrix.sum_apply,flux_apply,mask]
  calc
    _ = ∑ a : G, (M.coord x).val * flux H a (M.coord y).val := by
      apply Finset.sum_congr rfl
      intro a _
      exact (braided_homogeneous H ω c _ _ (M.coord x).property (M.coord y).property a).symm
    _ = _ := by rw [← Finset.mul_sum,total]

include c norm in
theorem connected : Module.finrank ℂ (𝟙_ C ⟶ M.X) = 1 := by
  let := F.unitSimple
  have := epi_of_ne_zero_to_simple D.vac_ne
  have ne : M.unit ≠ 0 := by
    intro h
    have e := M.unit_eval
    rw [h] at e
    simp at e
  apply finrank_eq_one M.unit ne
  intro f
  let z := (M.coord (D.vac ≫ f)).val 1 1
  refine ⟨z,?_⟩
  apply (cancel_epi D.vac).mp
  apply M.coord_ext
  rw [Linear.comp_smul,map_smul,Submodule.coe_smul_of_tower,M.unit_eval]
  exact (WeylLib.Ribbon.Loop.EdgePair.connected H ω c norm
    (M.coord (D.vac ≫ f)).property (M.neutral f) (M.invariant f)).symm

include c norm cosets in
theorem section_id : M.sectionMap ≫ M.prod = 𝟙 M.X := by
  apply D.test
  intro x
  apply M.coord_ext
  rw [← Category.assoc,M.mult,M.section_eval,split_id H ω c rep cosets norm,Category.comp_id]

include c cosets in
theorem left_module : M.prod ≫ M.sectionMap =
    (M.X ◁ M.sectionMap) ≫ (α_ M.X M.X M.X).inv ≫ (M.prod ▷ M.X) := by
  apply D.test_pair
  intro x y
  apply M.inj
  rw [← Category.assoc,M.section_eval,M.prod_eval,← Category.assoc,D.right,M.tensor_left,
    M.section_eval,split_left H ω c rep cosets _ _ (M.coord x).property]

theorem right_module : M.prod ≫ M.sectionMap =
    (M.sectionMap ▷ M.X) ≫ (α_ M.X M.X M.X).hom ≫ (M.X ◁ M.prod) := by
  apply D.test_pair
  intro x y
  apply M.inj
  rw [← Category.assoc,M.section_eval,M.prod_eval,← Category.assoc,D.left,M.tensor_right,
    M.section_eval,split_right]

include c cosets in
theorem maximal (closed : IsAlgClosed ℂ) :
    F.fpdim M.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 := by
  apply D.regular.maximal closed
  rw [M.size,M.coord.finrank_eq,channel_dimension H ω c rep cosets]

noncomputable def lagrangian (closed : IsAlgClosed ℂ) : LagrangianAlgebra C := by
  letI : MonObj M.X :=
    { one := M.unit
      mul := M.prod
      one_mul := M.unit_left
      mul_one := M.unit_right
      mul_assoc := M.associative }
  letI : IsCommMonObj M.X := ⟨M.braided c⟩
  exact
    { X := M.X
      connected := M.connected c norm
      splitMul := M.sectionMap
      split_id := M.section_id c norm cosets
      linear_left := M.left_module c cosets
      linear_right := M.right_module
      maximal := M.maximal c cosets closed }

end ChannelModel
end WeylLib.Topo
