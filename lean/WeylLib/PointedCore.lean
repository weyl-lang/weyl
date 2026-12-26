import WeylLib.DoubleFusion
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-! The matrix realization of a pointed braided category, with the
associator and tensor product of Weyl's graded vector spaces. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
open Topo.DoubleRep.CenterModel (trivial)
noncomputable section

abbrev Vec (A : Type) [Group A] := Graded (trivial A)
abbrev line {A : Type} [Group A] (a : A) := TwistedDouble.line (trivial A) a

structure Pairing (A : Type) [CommGroup A] where
  r : A → A → ℂˣ
  left : ∀ x y z, r (x*y) z = r x z * r y z
  right : ∀ x y z, r x (y*z) = r x y * r x z

variable {A : Type} [CommGroup A]

namespace Pairing
variable (R : Pairing A)

@[simp] lemma one_left (x : A) : R.r 1 x = 1 := by
  simpa using (mul_left_cancel (a := R.r 1 x) (b := R.r 1 x) (c := 1)
    (by rw [← R.left, mul_one, mul_one]))

@[simp] lemma one_right (x : A) : R.r x 1 = 1 := by
  simpa using (mul_left_cancel (a := R.r x 1) (b := R.r x 1) (c := 1)
    (by rw [← R.right, mul_one, mul_one]))

def swap (X Y : Vec A) : X ⊗ Y ≅ Y ⊗ X :=
  permIso (Equiv.prodComm X.I Y.I) (fun _ => mul_comm _ _)
    (fun i => R.r (X.deg i.1) (Y.deg i.2))

theorem swap_naturality {X Y Z W : Vec A} (f : X ⟶ Y) (g : Z ⟶ W) :
    (f ⊗ₘ g) ≫ (R.swap Y W).hom = (R.swap X Z).hom ≫ (g ⊗ₘ f) := by
  apply Map.ext
  rintro ⟨x,z⟩ ⟨w,y⟩
  unfold swap
  erw [comp_perm,perm_comp]
  · change f.mat x y * g.mat z w * ↑(R.r (Y.deg y) (W.deg w)) =
      ↑(R.r (X.deg x) (Z.deg z)) * (g.mat z w * f.mat x y)
    by_cases hf : f.mat x y = 0
    · simp [hf]
    by_cases hg : g.mat z w = 0
    · simp [hg]
    rw [f.preserves _ _ hf, g.preserves _ _ hg]
    ac_rfl
  all_goals exact fun _ => mul_comm _ _

theorem actSwap (X Y : Vec A) : Acts (R.swap X Y).hom
    (fun i => (i.2,i.1)) (fun i => ↑(R.r (X.deg i.1) (Y.deg i.2))) :=
  fun _ _ => rfl

theorem actInv (X Y Z : Vec A) : Acts (α_ X Y Z).inv
    (fun i => ((i.1,i.2.1),i.2.2)) (fun _ => 1) := by
  have h : Acts (α_ X Y Z).inv
      (fun i => ((i.1,i.2.1),i.2.2)) (fun _ => ↑((1:ℂˣ)⁻¹)) := fun _ _ => rfl
  simpa using h

@[instance_reducible] def braided : BraidedCategory (Vec A) where
  braiding := R.swap
  braiding_naturality_right X _ _ f := R.swap_naturality (𝟙 X) f
  braiding_naturality_left f Z := R.swap_naturality f (𝟙 Z)
  hexagon_forward X Y Z := by
    have l := (actAssoc X Y Z).comp ((R.actSwap X (Y ⊗ Z)).comp (actAssoc Y Z X))
    have r := ((R.actSwap X Y).tensor (actId Z)).comp
      ((actAssoc Y X Z).comp ((actId Y).tensor (R.actSwap X Z)))
    apply Map.ext
    rintro ⟨⟨x,y⟩,z⟩ j
    erw [l _ _, r _ _]
    congr 1
    change (1:ℂ) * (↑(R.r (X.deg x) (Y.deg y * Z.deg z)) * 1) =
      (↑(R.r (X.deg x) (Y.deg y)) * 1) * (1 * (1 * ↑(R.r (X.deg x) (Z.deg z))))
    simp [R.right]
  hexagon_reverse X Y Z := by
    have l := (actInv X Y Z).comp ((R.actSwap (X ⊗ Y) Z).comp (actInv Z X Y))
    have r := ((actId X).tensor (R.actSwap Y Z)).comp
      ((actInv X Z Y).comp ((R.actSwap X Z).tensor (actId Y)))
    apply Map.ext
    rintro ⟨x,y,z⟩ j
    erw [l _ _,r _ _]
    congr 1
    change (1:ℂ) * (↑(R.r (X.deg x * Y.deg y) (Z.deg z)) * 1) =
      (1 * ↑(R.r (Y.deg y) (Z.deg z))) * (1 * (↑(R.r (X.deg x) (Z.deg z)) * 1))
    simp [R.left,mul_comm]

theorem link (a b : A) :
    Matrix.trace ((R.swap (line b) (line a)).inv ≫ (R.swap (line a) (line b)).inv).mat =
    ↑((R.r b a * R.r a b)⁻¹) := by
  change (∑ i : Unit × Unit, ∑ j : Unit × Unit,
    (R.swap (line b) (line a)).inv.mat i j * (R.swap (line a) (line b)).inv.mat j i) = _
  simp only [Fintype.sum_prod_type,Fintype.sum_unique]
  change ((R.r b a)⁻¹ : ℂˣ).val * ((R.r a b)⁻¹ : ℂˣ).val = _
  rw [← Units.val_mul,mul_inv]

theorem spin (a : A) : Matrix.trace (R.swap (line a) (line a)).hom.mat = ↑(R.r a a) := by
  change (∑ i : Unit × Unit, (R.swap (line a) (line a)).hom.mat i i) = _
  simp only [Fintype.sum_prod_type,Fintype.sum_unique]
  rfl

end Pairing

variable {q : ℕ} [NeZero q]

abbrev Cyclic (q : ℕ) := Multiplicative (ZMod q)
abbrev Lattice (q : ℕ) := Cyclic q × Cyclic q

def root (x : ZMod q) : ℂˣ where
  val := ZMod.stdAddChar x
  inv := ZMod.stdAddChar (-x)
  val_inv := by rw [← AddChar.map_add_eq_mul,add_neg_cancel,AddChar.map_zero_eq_one]
  inv_val := by rw [← AddChar.map_add_eq_mul,neg_add_cancel,AddChar.map_zero_eq_one]

@[simp] lemma root_zero : root (0 : ZMod q) = 1 :=
  Units.ext (AddChar.map_zero_eq_one _)

lemma root_add (x y : ZMod q) : root (x+y) = root x * root y :=
  Units.ext (AddChar.map_add_eq_mul _ _ _)

lemma root_injective : Function.Injective (root (q := q)) :=
  fun _ _ h => ZMod.injective_stdAddChar (congrArg Units.val h)

def double (q : ℕ) [NeZero q] : Pairing (Lattice q) where
  r a b := root (a.2.toAdd * b.1.toAdd)
  left a b c := by simp [add_mul,root_add]
  right a b c := by simp [mul_add,root_add]

/-- A transparent simple has both flux and charge zero. -/
theorem transparent (a : Lattice q)
    (h : ∀ b, (double q).r a b * (double q).r b a = 1) : a = 1 := by
  have test (b : Lattice q) : a.2.toAdd * b.1.toAdd + b.2.toAdd * a.1.toAdd = 0 :=
    root_injective (by rw [root_add,root_zero]; exact h b)
  apply Prod.ext
  · exact Multiplicative.toAdd.injective (by simpa using test (1,Multiplicative.ofAdd 1))
  · exact Multiplicative.toAdd.injective (by simpa using test (Multiplicative.ofAdd 1,1))

end
end WeylLib.Pointed
