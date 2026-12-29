import WeylLib.TwistedDoubleLift
import Mathlib.CategoryTheory.Monoidal.Braided.Basic

/-!
# The boundary functor of an autoequivalence fixing the electric algebra

A map `X ⟶ B ⊗ Y` in a center contracts along a point `c : B ⟶ 𝟙` of the
algebra `B` to a map of the underlying objects. For the electric algebra
every degree-preserving map arises in this way from exactly one central map.
A braided functor `F` with a point of the image algebra therefore acts on all
degree-preserving maps, including those that ignore the half-braidings.
-/
namespace WeylLib.Topo.CentralPoint
open CategoryTheory MonoidalCategory BraidedCategory
open Functor.LaxMonoidal Functor.OplaxMonoidal Functor.Monoidal
open scoped MonObj
universe v u
variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

section Base
variable {b x y z w : C} {m : b ⊗ b ⟶ b} {c : b ⟶ 𝟙_ C}

private theorem one_side (hm : m ≫ c = (c ⊗ₘ c) ≫ (λ_ _).hom) :
    m ≫ c = b ◁ c ≫ (ρ_ b).hom ≫ c := by
  rw [hm, tensorHom_def', Category.assoc, ← rightUnitor_naturality, unitors_equal]

private theorem base_star (hm : m ≫ c = (c ⊗ₘ c) ≫ (λ_ _).hom) (f : x ⟶ b ⊗ y) (g : y ⟶ b ⊗ z) :
    (f ≫ b ◁ g ≫ (α_ b b z).inv ≫ m ▷ z) ≫ c ▷ z ≫ (λ_ z).hom =
      (f ≫ c ▷ y ≫ (λ_ y).hom) ≫ g ≫ c ▷ z ≫ (λ_ z).hom := by
  simp only [Category.assoc]
  congr 1
  rw [← comp_whiskerRight_assoc, one_side hm]
  calc
    _ = b ◁ (g ≫ c ▷ z ≫ (λ_ z).hom) ≫ c ▷ z ≫ (λ_ z).hom := by monoidal
    _ = _ := by rw [whisker_exchange_assoc, leftUnitor_naturality]

private theorem base_unit {i : 𝟙_ C ⟶ b} (hi : i ≫ c = 𝟙 _) (h : x ⟶ y) :
    (h ≫ (λ_ y).inv ≫ i ▷ y) ≫ c ▷ y ≫ (λ_ y).hom = h := by
  simp only [Category.assoc]
  rw [← comp_whiskerRight_assoc, hi]
  simp

private theorem base_pair (hm : m ≫ c = (c ⊗ₘ c) ≫ (λ_ _).hom) (f : x ⟶ b ⊗ y) (g : z ⟶ b ⊗ w)
    (t : y ⊗ b ⟶ b ⊗ y) (ht : t ≫ c ▷ y = y ◁ c ≫ (ρ_ y).hom ≫ (λ_ y).inv) :
    ((f ⊗ₘ g) ≫ ((α_ b y (b ⊗ w)).hom ≫ b ◁ (α_ y b w).inv ≫ b ◁ t ▷ w ≫
      b ◁ (α_ b y w).hom ≫ (α_ b b (y ⊗ w)).inv) ≫ m ▷ (y ⊗ w)) ≫
        c ▷ (y ⊗ w) ≫ (λ_ (y ⊗ w)).hom =
      (f ≫ c ▷ y ≫ (λ_ y).hom) ⊗ₘ (g ≫ c ▷ w ≫ (λ_ w).hom) := by
  simp only [Category.assoc]
  rw [← comp_whiskerRight_assoc, one_side hm]
  have key : (α_ b y (b ⊗ w)).hom ≫ b ◁ (α_ y b w).inv ≫ b ◁ t ▷ w ≫
      b ◁ (α_ b y w).hom ≫ (α_ b b (y ⊗ w)).inv ≫ (b ◁ c ≫ (ρ_ b).hom ≫ c) ▷ (y ⊗ w) ≫
      (λ_ (y ⊗ w)).hom = (c ▷ y ≫ (λ_ y).hom) ⊗ₘ (c ▷ w ≫ (λ_ w).hom) := by
    calc
      _ = (α_ b y (b ⊗ w)).hom ≫ b ◁ (α_ y b w).inv ≫
          b ◁ (t ≫ c ▷ y) ▷ w ≫ b ◁ (λ_ y).hom ▷ w ≫ c ▷ (y ⊗ w) ≫
          (λ_ _).hom := by monoidal
      _ = _ := by rw [ht, tensorHom_def']; monoidal
  rw [key, tensorHom_comp_tensorHom]
end Base

noncomputable section

/-- An algebra map to the tensor unit which need not respect the half-braiding. -/
structure Point (B : Center C) [MonObj B] where
  hom : B.1 ⟶ 𝟙_ C
  one : (η[B]).f ≫ hom = 𝟙 _
  mul : (μ[B]).f ≫ hom = (hom ⊗ₘ hom) ≫ (λ_ _).hom

variable {B X Y Z W : Center C} [MonObj B] (c : Point B)

def contract (f : X ⟶ B ⊗ Y) : X.1 ⟶ Y.1 := f.f ≫ c.hom ▷ Y.1 ≫ (λ_ Y.1).hom

/-- Composition of free-module maps, in terms of their generators. -/
def star (f : X ⟶ B ⊗ Y) (g : Y ⟶ B ⊗ Z) : X ⟶ B ⊗ Z :=
  f ≫ B ◁ g ≫ (α_ B B Z).inv ≫ μ[B] ▷ Z

set_option backward.isDefEq.respectTransparency false in
theorem contract_star (f : X ⟶ B ⊗ Y) (g : Y ⟶ B ⊗ Z) :
    contract c (star f g) = contract c f ≫ contract c g := by
  have e : (star f g).f = f.f ≫ B.1 ◁ g.f ≫ (α_ B.1 B.1 Z.1).inv ≫ μ[B].f ▷ Z.1 := by
    simp only [star, Center.comp_f, Center.whiskerLeft_f, Center.whiskerRight_f,
      Center.associator_inv_f]
  unfold contract
  rw [e]
  exact base_star c.mul f.f g.f

set_option backward.isDefEq.respectTransparency false in
theorem contract_unit (h : X ⟶ Y) :
    contract c (h ≫ (λ_ Y).inv ≫ η[B] ▷ Y) = h.f := by
  have e : (h ≫ (λ_ Y).inv ≫ η[B] ▷ Y).f = h.f ≫ (λ_ Y.1).inv ≫ η[B].f ▷ Y.1 := by
    simp only [Center.comp_f, Center.whiskerRight_f, Center.leftUnitor_inv_f]
  unfold contract
  rw [e]
  exact base_unit c.one h.f

/-- The tensor product of free-module maps. -/
def pair (f : X ⟶ B ⊗ Y) (g : Z ⟶ B ⊗ W) : X ⊗ Z ⟶ B ⊗ (Y ⊗ W) :=
  (f ⊗ₘ g) ≫ tensorμ B Y B W ≫ μ[B] ▷ (Y ⊗ W)

set_option backward.isDefEq.respectTransparency false in
theorem slide (Y : Center C) {V : C} (h : V ⟶ 𝟙_ C) :
    (Y.2.β V).hom ≫ h ▷ Y.1 = Y.1 ◁ h ≫ (ρ_ Y.1).hom ≫ (λ_ Y.1).inv := by
  rw [← Y.2.naturality]
  have e := congrArg (fun f => f.f) (braiding_tensorUnit_right Y)
  simp only [Center.comp_f, Center.leftUnitor_inv_f, Center.rightUnitor_hom_f] at e
  exact congrArg (Y.1 ◁ h ≫ ·) e

set_option backward.isDefEq.respectTransparency false in
theorem contract_pair (f : X ⟶ B ⊗ Y) (g : Z ⟶ B ⊗ W) :
    contract c (pair f g) = contract c f ⊗ₘ contract c g := by
  have e : (pair f g).f = (f.f ⊗ₘ g.f) ≫ ((α_ B.1 Y.1 (B.1 ⊗ W.1)).hom ≫
      B.1 ◁ (α_ Y.1 B.1 W.1).inv ≫ B.1 ◁ (Y.2.β B.1).hom ▷ W.1 ≫
      B.1 ◁ (α_ B.1 Y.1 W.1).hom ≫ (α_ B.1 B.1 (Y.1 ⊗ W.1)).inv) ≫
      μ[B].f ▷ (Y.1 ⊗ W.1) := by
    simp only [pair, tensorμ, Center.comp_f, Center.whiskerLeft_f, Center.whiskerRight_f,
      Center.associator_inv_f, Center.associator_hom_f, Center.tensor_f]
    rfl
  unfold contract
  rw [e]
  exact base_pair c.mul f.f g.f (Y.2.β B.1).hom (slide Y c.hom)

theorem contract_before (h : X ⟶ Y) (f : Y ⟶ B ⊗ Z) :
    contract c (h ≫ f) = h.f ≫ contract c f := by
  simp only [contract, Center.comp_f, Category.assoc]

set_option backward.isDefEq.respectTransparency false in
theorem contract_after (f : X ⟶ B ⊗ Y) (h : Y ⟶ Z) :
    contract c (f ≫ B ◁ h) = contract c f ≫ h.f := by
  have e : (f ≫ B ◁ h).f = f.f ≫ B.1 ◁ h.f := by
    simp only [Center.comp_f, Center.whiskerLeft_f]
  unfold contract
  rw [e, Category.assoc, Category.assoc, Category.assoc, ← leftUnitor_naturality,
    whisker_exchange_assoc]

variable (F : Center C ⥤ Center C) [F.Braided]

/-- The image under `F` of a free-module map, over the image algebra. -/
def image (f : X ⟶ B ⊗ Y) : F.obj X ⟶ F.obj B ⊗ F.obj Y := F.map f ≫ δ F B Y

attribute [local instance] Functor.monObjObj

theorem image_star (f : X ⟶ B ⊗ Y) (g : Y ⟶ B ⊗ Z) :
    image F (star f g) = star (image F f) (image F g) := by
  simp only [image, star, Functor.map_comp, Category.assoc, Functor.obj.μ_def,
    map_whiskerLeft, map_whiskerRight, map_associator_inv, whiskerLeft_comp, comp_whiskerRight,
    μ_δ_assoc, μ_δ, Category.comp_id]

theorem image_unit (h : X ⟶ Y) :
    image F (h ≫ (λ_ Y).inv ≫ η[B] ▷ Y) = F.map h ≫ (λ_ _).inv ≫ η[F.obj B] ▷ F.obj Y := by
  simp only [image, Functor.map_comp, Category.assoc, Functor.obj.η_def,
    map_leftUnitor_inv, map_whiskerRight, comp_whiskerRight, μ_δ_assoc, μ_δ, Category.comp_id]

theorem image_pair (f : X ⟶ B ⊗ Y) (g : Z ⟶ B ⊗ W) :
    Functor.LaxMonoidal.μ F X Z ≫ image F (pair f g) = pair (image F f) (image F g) ≫ F.obj B ◁ Functor.LaxMonoidal.μ F Y W := by
  have h := tensorμ_comp_μ_tensorHom_μ_comp_μ F B Y B W
  have e : Functor.LaxMonoidal.μ F X Z ≫ F.map (f ⊗ₘ g) =
      (F.map f ⊗ₘ F.map g) ≫ Functor.LaxMonoidal.μ F _ _ := (μ_natural F f g).symm
  have k : tensorμ (F.obj B) (F.obj Y) (F.obj B) (F.obj W) ≫
      (Functor.LaxMonoidal.μ F B B ⊗ₘ Functor.LaxMonoidal.μ F Y W) =
      (Functor.LaxMonoidal.μ F B Y ⊗ₘ Functor.LaxMonoidal.μ F B W) ≫
        Functor.LaxMonoidal.μ F (B ⊗ Y) (B ⊗ W) ≫ F.map (tensorμ B Y B W) ≫ δ F _ _ := by
    rw [← cancel_mono (Functor.LaxMonoidal.μ F (B ⊗ B) (Y ⊗ W))]
    simpa using h
  have d : (δ F B Y ⊗ₘ δ F B W) ≫
      (Functor.LaxMonoidal.μ F B Y ⊗ₘ Functor.LaxMonoidal.μ F B W) = 𝟙 _ := by
    rw [tensorHom_comp_tensorHom, δ_μ, δ_μ, id_tensorHom_id]
  simp only [image, pair, Functor.map_comp, Category.assoc, Functor.obj.μ_def,
    map_whiskerRight, μ_δ, Category.comp_id]
  rw [← Category.assoc (Functor.LaxMonoidal.μ F X Z), e, ← tensorHom_comp_tensorHom]
  have t : (Functor.LaxMonoidal.μ F B B ≫ F.map μ[B]) ▷ (F.obj Y ⊗ F.obj W) ≫
      F.obj B ◁ Functor.LaxMonoidal.μ F Y W =
      (Functor.LaxMonoidal.μ F B B ⊗ₘ Functor.LaxMonoidal.μ F Y W) ≫
        F.map μ[B] ▷ F.obj (Y ⊗ W) := by
    rw [comp_whiskerRight, Category.assoc, ← whisker_exchange, tensorHom_def, Category.assoc]
  rw [Category.assoc, Category.assoc, t, ← Category.assoc (tensorμ _ _ _ _), k]
  simp only [Category.assoc]
  rw [← Category.assoc (δ F B Y ⊗ₘ δ F B W), d, Category.id_comp]

end

end WeylLib.Topo.CentralPoint

namespace WeylLib.Cohomology.TwistedDouble.Stabilizer
open CategoryTheory MonoidalCategory Graded Twist Topo Induction Topo.CentralPoint
open scoped MonObj
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable {X Y Z W : TwistedDouble ω}

/-- Evaluation of functions on `G` at the identity. -/
def evaluate (ω : Twist G) : Point (Electric.bulk ω) where
  hom := Electric.first (𝟙_ (Graded ω))
  one := by
    apply Map.ext
    rintro ⟨⟩ ⟨⟩
    change (∑ p : Unit × G, (1:ℂ) * (if p = ((),1) then 1 else 0)) =
      (1 : Matrix Unit Unit ℂ) () ()
    simp
  mul := by
    apply Map.ext
    rintro ⟨⟨⟨⟩,s⟩,⟨⟩,t⟩ ⟨⟩
    change (∑ p : Unit × G, (if s = t ∧ ((),t) = p then (1:ℂ) else 0) *
        (if p = ((),1) then 1 else 0)) = ∑ q : Unit × Unit,
        ((if ((),s) = (q.1,(1:G)) then (1:ℂ) else 0) *
          (if ((),t) = (q.2,(1:G)) then 1 else 0)) * (if q.2 = () then ↑(1:ℂˣ) else 0)
    simp only [Fintype.sum_prod_type, Fintype.sum_unique]
    by_cases h : s = t
    · subst h; by_cases k : s = 1 <;> simp [k]
    · by_cases k : t = 1
      · subst k; simp [h]
      · simp [h, k]

theorem contract_entry (f : X ⟶ Electric.bulk ω ⊗ Y) (i : X.1.I) (j : Y.1.I) :
    (contract (evaluate ω) f).mat i j = f.f.mat i (((),1),j) := by
  change (∑ p : (Unit × G) × Y.1.I, f.f.mat i p * ∑ q : Unit × Y.1.I,
    ((if p.1 = (q.1,1) then (1:ℂ) else 0) * (if p.2 = q.2 then 1 else 0)) *
      (if q.2 = j then ↑(1:ℂˣ) else 0)) = _
  rw [Fintype.sum_eq_single (((),1),j)]
  · simp [Fintype.sum_prod_type]
    rfl
  · rintro ⟨⟨⟨⟩,s⟩,k⟩ ne
    by_cases h : s = 1
    · subst h
      have hk : k ≠ j := fun e => ne (by rw [e])
      simp [Fintype.sum_prod_type, hk]
    · simp [h]

theorem act_bulk (x a b : G) (j l : Y.1.I) :
    act (Electric.bulk ω ⊗ Y) x (((),a),j) (((),b),l) =
      if a*x = b then act Y x j l else 0 := by
  refine (act_tensor (Electric.bulk ω) Y x ((),a) ((),b) j l).trans ?_
  rw [Electric.neutral, gamma_unit, Electric.shift]
  simp

theorem tensor_push (f : X.1 ⟶ (Electric.bulk ω ⊗ Y).1) (a x : G) (i : X.1.I) (l : Y.1.I) :
    (f.mat * act (Electric.bulk ω ⊗ Y) x) i (((),a*x),l) =
      ∑ j, f.mat i (((),a),j) * act Y x j l := by
  change (∑ p : (Unit × G) × Y.1.I, f.mat i p * act (Electric.bulk ω ⊗ Y) x p (((),a*x),l)) = _
  rw [Fintype.sum_prod_type, Fintype.sum_eq_single ((),a)]
  · refine Finset.sum_congr rfl fun j _ => ?_
    exact congrArg (_ * ·) ((act_bulk x a (a*x) j l).trans (ite_eq_left rfl))
  · rintro ⟨⟨⟩,b⟩ ne
    refine Finset.sum_eq_zero fun j _ => ?_
    have hb : b * x ≠ a * x := fun e => ne (by rw [mul_right_cancel e])
    exact (congrArg (_ * ·) ((act_bulk x b (a*x) j l).trans (ite_eq_right hb))).trans
      (mul_zero _)

/-- The unique central map whose contraction is a given degree-preserving map. -/
def hat (m : X.1 ⟶ Y.1) : X ⟶ Electric.bulk ω ⊗ Y where
  f := {
    mat := fun i p => (undo X p.1.2 * m.mat * act Y p.1.2) i p.2
    preserves := by
      rintro i ⟨⟨⟨⟩,a⟩,l⟩ h
      obtain ⟨j,_,hj⟩ := Finset.exists_ne_zero_of_sum_ne_zero
        (show ∑ j, (undo X a * m.mat) i j * act Y a j l ≠ 0 from h)
      obtain ⟨k,_,hk⟩ := Finset.exists_ne_zero_of_sum_ne_zero
        (show ∑ k, undo X a i k * m.mat k j ≠ 0 from left_ne_zero_of_mul hj)
      change _ = (Electric.bulk ω).1.deg ((),a) * Y.1.deg l
      rw [Electric.neutral, one_mul, shifted Y _ _ _ (right_ne_zero_of_mul hj),
        ← m.preserves _ _ (right_ne_zero_of_mul hk)]
      exact undo_shift X _ _ _ (left_ne_zero_of_mul hk) }
  comm := (commute _ _ _).mpr (by
    intro x
    ext i ⟨⟨⟨⟩,b⟩,l⟩
    obtain ⟨a,rfl⟩ := (Equiv.mulRight x).surjective b
    rw [show (Equiv.mulRight x) a = a*x from rfl, tensor_push]
    change (∑ j, (undo X a * m.mat * act Y a) i j * act Y x j l) =
      ∑ k, act X x i k * (undo X (a*x) * m.mat * act Y (a*x)) k l
    have left : (∑ j, (undo X a * m.mat * act Y a) i j * act Y x j l) =
        ((undo X a * m.mat) * (act Y a * act Y x)) i l := by
      rw [← Matrix.mul_assoc]; rfl
    have right : (∑ k, act X x i k * (undo X (a*x) * m.mat * act Y (a*x)) k l) =
        ((act X x * (undo X (a*x) * m.mat)) * act Y (a*x)) i l := by
      rw [Matrix.mul_assoc (act X x)]; rfl
    rw [left, right, Matrix.mul_apply, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [transport, projective, mul_assoc])

theorem contract_hat (m : X.1 ⟶ Y.1) : contract (evaluate ω) (hat m) = m := by
  have one : undo X 1 = 1 := by simpa [act_one] using act_undo X 1
  apply Map.ext
  intro i j
  rw [contract_entry]
  change (undo X 1 * m.mat * act Y 1) i j = _
  rw [one, act_one, Matrix.one_mul, Matrix.mul_one]

theorem contract_injective :
    Function.Injective (contract (evaluate ω) : (X ⟶ Electric.bulk ω ⊗ Y) → _) := by
  intro f g h
  have key (f : X ⟶ Electric.bulk ω ⊗ Y) (a : G) (i : X.1.I) (l : Y.1.I) :
      f.f.mat i (((),a),l) =
        (undo X a * (contract (evaluate ω) f).mat * act Y a) i l := by
    have q (k : X.1.I) : (act X a * f.f.mat) k (((),a),l) =
        ((contract (evaluate ω) f).mat * act Y a) k l := by
      have p := tensor_push f.f 1 a k l
      rw [(commute _ _ _).mp f.comm a, one_mul] at p
      exact p.trans (Finset.sum_congr rfl fun j _ =>
        congrArg (· * _) (contract_entry f k j).symm)
    calc
      _ = (undo X a * (act X a * f.f.mat)) i (((),a),l) := by
        rw [← Matrix.mul_assoc, mul_eq_one_comm.mp (act_undo X a), Matrix.one_mul]
      _ = ∑ k, undo X a i k * ((contract (evaluate ω) f).mat * act Y a) k l :=
        Finset.sum_congr rfl fun k _ => congrArg (_ * ·) (q k)
      _ = _ := by rw [Matrix.mul_assoc]; rfl
  apply Center.ext
  apply Map.ext
  rintro i ⟨⟨⟨⟩,a⟩,l⟩
  rw [key f, key g, h]

end
end WeylLib.Cohomology.TwistedDouble.Stabilizer
