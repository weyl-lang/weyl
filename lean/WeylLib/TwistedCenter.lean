import WeylLib.Twisted
import Mathlib.CategoryTheory.Simple
import Mathlib.CategoryTheory.Monoidal.Center
import Mathlib.CategoryTheory.Monoidal.Rigid.Basic
import Mathlib.CategoryTheory.Monoidal.Linear
import Mathlib.Algebra.Module.TransferInstance

namespace WeylLib.Cohomology
open CategoryTheory MonoidalCategory
noncomputable section

structure Twist (G : Type) [Group G] where
  phase : G → G → G → ℂˣ
  cocycle : IsThreeCocycle phase
  normalized : ∀ x y, phase x 1 y = 1

variable {G : Type} [Group G] {ω : Twist G}

structure Graded (ω : Twist G) where
  I : Type
  [fin : Fintype I]
  [dec : DecidableEq I]
  deg : I → G

attribute [instance] Graded.fin Graded.dec

namespace Graded

variable {X Y Z W : Graded ω}

structure Map (X Y : Graded ω) where
  mat : Matrix X.I Y.I ℂ
  preserves : ∀ i j, mat i j ≠ 0 → X.deg i = Y.deg j

def identity (X : Graded ω) : Map X X where
  mat := 1
  preserves i j h := by
    by_cases e : i = j
    · rw [e]
    · simp [e] at h

def compose (f : Map X Y) (g : Map Y Z) : Map X Z where
  mat := f.mat * g.mat
  preserves i k h := by
    obtain ⟨j,_,hj⟩ := Finset.exists_ne_zero_of_sum_ne_zero
      (show ∑ j, f.mat i j * g.mat j k ≠ 0 from h)
    exact (f.preserves i j (left_ne_zero_of_mul hj)).trans
      (g.preserves j k (right_ne_zero_of_mul hj))

@[ext] theorem Map.ext {f g : Map X Y} (h : ∀ i j, f.mat i j = g.mat i j) : f = g := by
  cases f
  cases g
  congr
  exact Matrix.ext h

instance : Category (Graded ω) where
  Hom := Map
  id := identity
  comp := compose
  id_comp f := Map.ext fun i j => by simp [compose, identity]
  comp_id f := Map.ext fun i j => by simp [compose, identity]
  assoc f g h := Map.ext fun i j => by simp [compose, Matrix.mul_assoc]

def prod (X Y : Graded ω) : Graded ω where
  I := X.I × Y.I
  deg i := X.deg i.1 * Y.deg i.2

def tensor (f : X ⟶ Y) (g : Z ⟶ W) : prod X Z ⟶ prod Y W where
  mat i j := f.mat i.1 j.1 * g.mat i.2 j.2
  preserves _ _ h := congrArg₂ (· * ·) (f.preserves _ _ (left_ne_zero_of_mul h))
    (g.preserves _ _ (right_ne_zero_of_mul h))

def perm (e : X.I ≃ Y.I) (d : ∀ i, X.deg i = Y.deg (e i)) (c : X.I → ℂˣ) :
    X ⟶ Y where
  mat i j := if e i = j then ↑(c i) else 0
  preserves i j h := by
    by_cases eq : e i = j
    · exact eq ▸ d i
    · simp [eq] at h

theorem perm_comp (e : X.I ≃ Y.I) (d : ∀ i, X.deg i = Y.deg (e i)) (c : X.I → ℂˣ)
    (f : Y ⟶ Z) (i : X.I) (j : Z.I) :
    (perm e d c ≫ f).mat i j = ↑(c i) * f.mat (e i) j := by
  change ∑ k, (if e i = k then (c i : ℂ) else 0) * f.mat k j = _
  simp [ite_mul]

theorem comp_perm (f : X ⟶ Y) (e : Y.I ≃ Z.I) (d : ∀ i, Y.deg i = Z.deg (e i))
    (c : Y.I → ℂˣ) (i : X.I) (j : Z.I) :
    (f ≫ perm e d c).mat i j = f.mat i (e.symm j) * ↑(c (e.symm j)) := by
  change ∑ k, f.mat i k * (if e k = j then (c k : ℂ) else 0) = _
  simp [← e.eq_symm_apply, mul_ite]

def permIso (e : X.I ≃ Y.I) (d : ∀ i, X.deg i = Y.deg (e i)) (c : X.I → ℂˣ) :
    X ≅ Y where
  hom := perm e d c
  inv := perm e.symm (fun j => by simp [d]) (fun j => (c (e.symm j))⁻¹)
  hom_inv_id := by
    apply Map.ext
    intro i j
    rw [perm_comp]
    change _ = (1 : Matrix X.I X.I ℂ) i j
    simp [perm, Matrix.one_apply, mul_ite]
  inv_hom_id := by
    apply Map.ext
    intro i j
    rw [perm_comp]
    change _ = (1 : Matrix Y.I Y.I ℂ) i j
    simp [perm, Matrix.one_apply, mul_ite]

def unit (ω : Twist G) : Graded ω where
  I := Unit
  deg _ := 1

instance : MonoidalCategoryStruct (Graded ω) where
  tensorObj := prod
  tensorHom := tensor
  whiskerLeft X _ _ f := tensor (𝟙 X) f
  whiskerRight f Y := tensor f (𝟙 Y)
  tensorUnit := unit ω
  associator X Y Z := permIso (Equiv.prodAssoc X.I Y.I Z.I)
    (fun _ => mul_assoc _ _ _) (fun i => ω.phase (X.deg i.1.1) (Y.deg i.1.2) (Z.deg i.2))
  leftUnitor X := permIso (Equiv.punitProd X.I) (fun _ => one_mul _) (fun _ => 1)
  rightUnitor X := permIso (Equiv.prodPUnit X.I) (fun _ => mul_one _) (fun _ => 1)

theorem id_entry (i j : X.I) : Map.mat (𝟙 X) i j = if i = j then 1 else 0 :=
  Matrix.one_apply

theorem tensor_entry (f : X ⟶ Y) (g : Z ⟶ W) (i : X.I × Z.I) (j : Y.I × W.I) :
    (f ⊗ₘ g).mat i j = f.mat i.1 j.1 * g.mat i.2 j.2 := rfl

theorem tensor_id (X Y : Graded ω) : (𝟙 X ⊗ₘ 𝟙 Y) = 𝟙 (X ⊗ Y) := by
  apply Map.ext
  rintro ⟨a,b⟩ ⟨c,d⟩
  erw [tensor_entry, id_entry, id_entry, id_entry]
  change (if a = c then (1 : ℂ) else 0) * (if b = d then 1 else 0) = if (a,b) = (c,d) then 1 else 0
  by_cases h : a = c <;> by_cases k : b = d <;> simp [h,k]

theorem tensor_mul {A B C D E F : Graded ω} (f : A ⟶ B) (g : D ⟶ E)
    (h : B ⟶ C) (k : E ⟶ F) :
    (f ⊗ₘ g) ≫ (h ⊗ₘ k) = (f ≫ h) ⊗ₘ (g ≫ k) := by
  apply Map.ext
  rintro ⟨a,d⟩ ⟨c,r⟩
  change (∑ i : B.I × E.I, (f.mat a i.1 * g.mat d i.2) * (h.mat i.1 c * k.mat i.2 r)) =
    (∑ i, f.mat a i * h.mat i c) * ∑ j, g.mat d j * k.mat j r
  rw [Fintype.sum_prod_type, Finset.sum_mul]
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ac_rfl

def Acts (f : X ⟶ Y) (e : X.I → Y.I) (c : X.I → ℂ) :=
  ∀ i j, f.mat i j = if e i = j then c i else 0

theorem Acts.comp {f : X ⟶ Y} {g : Y ⟶ Z} {e : X.I → Y.I} {d : Y.I → Z.I}
    {c : X.I → ℂ} {b : Y.I → ℂ} (h : Acts f e c) (k : Acts g d b) :
    Acts (f ≫ g) (fun i => d (e i)) (fun i => c i * b (e i)) := by
  intro i j
  change ∑ r, f.mat i r * g.mat r j = _
  unfold Acts at h k
  simp only [h, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [k, mul_ite, mul_zero]

theorem Acts.tensor {f : X ⟶ Y} {g : Z ⟶ W} {e : X.I → Y.I} {d : Z.I → W.I}
    {c : X.I → ℂ} {b : Z.I → ℂ} (h : Acts f e c) (k : Acts g d b) :
    Acts (f ⊗ₘ g) (fun i => (e i.1, d i.2)) (fun i => c i.1 * b i.2) := by
  rintro ⟨i,j⟩ ⟨u,v⟩
  erw [tensor_entry, h, k]
  change (if e i = u then c i else 0) * (if d j = v then b j else 0) = if (e i,d j) = (u,v) then c i * b j else 0
  by_cases a : e i = u <;> by_cases r : d j = v <;> simp [a,r]

theorem actId (X : Graded ω) : Acts (𝟙 X) id (fun _ => 1) := fun i j => id_entry i j

theorem actAssoc (X Y Z : Graded ω) : Acts (α_ X Y Z).hom
    (fun i => (i.1.1,i.1.2,i.2)) (fun i => ↑(ω.phase (X.deg i.1.1) (Y.deg i.1.2) (Z.deg i.2))) :=
  fun _ _ => rfl

theorem assoc_nat {A B C D E F : Graded ω} (f : A ⟶ D) (g : B ⟶ E) (h : C ⟶ F) :
    ((f ⊗ₘ g) ⊗ₘ h) ≫ (α_ D E F).hom = (α_ A B C).hom ≫ (f ⊗ₘ (g ⊗ₘ h)) := by
  apply Map.ext
  rintro ⟨⟨a,b⟩,c⟩ ⟨d,e,r⟩
  change (_ ≫ (permIso _ (fun _ => mul_assoc _ _ _) _).hom).mat _ _ = ((permIso _ (fun _ => mul_assoc _ _ _) _).hom ≫ _).mat _ _
  erw [comp_perm, perm_comp]
  change (f.mat a d * g.mat b e * h.mat c r) * (ω.phase (D.deg d) (E.deg e) (F.deg r) : ℂ) =
    (ω.phase (A.deg a) (B.deg b) (C.deg c) : ℂ) * (f.mat a d * (g.mat b e * h.mat c r))
  by_cases hf : f.mat a d = 0
  · simp [hf]
  by_cases hg : g.mat b e = 0
  · simp [hg]
  by_cases hh : h.mat c r = 0
  · simp [hh]
  rw [f.preserves _ _ hf, g.preserves _ _ hg, h.preserves _ _ hh]
  ac_rfl
  all_goals exact fun _ => mul_assoc _ _ _

theorem pentagon (A B C D : Graded ω) :
    ((α_ A B C).hom ⊗ₘ 𝟙 D) ≫ (α_ A (B ⊗ C) D).hom ≫ (𝟙 A ⊗ₘ (α_ B C D).hom) =
      (α_ (A ⊗ B) C D).hom ≫ (α_ A B (C ⊗ D)).hom := by
  have h := ((actAssoc A B C).tensor (actId D)).comp
    ((actAssoc A (B ⊗ C) D).comp ((actId A).tensor (actAssoc B C D)))
  have k := (actAssoc (A ⊗ B) C D).comp (actAssoc A B (C ⊗ D))
  apply Map.ext
  rintro ⟨⟨⟨a,b⟩,c⟩,d⟩ j
  erw [h _ _, k _ _]
  congr 1
  have eq := congrArg (fun z : ℂˣ => (z : ℂ)) (ω.cocycle (A.deg a) (B.deg b) (C.deg c) (D.deg d))
  simp only [Units.val_mul] at eq
  simp only [id_eq, one_mul, mul_one]
  exact (by ac_rfl : _ = (ω.phase (B.deg b) (C.deg c) (D.deg d) : ℂ) *
    ↑(ω.phase (A.deg a) (B.deg b * C.deg c) (D.deg d)) *
    ↑(ω.phase (A.deg a) (B.deg b) (C.deg c))).trans eq

theorem left_nat (f : X ⟶ Y) :
    (𝟙 (𝟙_ (Graded ω)) ⊗ₘ f) ≫ (λ_ Y).hom = (λ_ X).hom ≫ f := by
  apply Map.ext
  rintro ⟨⟨⟩,a⟩ b
  change (_ ≫ (permIso _ (fun _ => one_mul _) _).hom).mat _ _ =
    ((permIso _ (fun _ => one_mul _) _).hom ≫ _).mat _ _
  erw [comp_perm, perm_comp, tensor_entry, id_entry]
  · simp; rfl
  all_goals exact fun _ => one_mul _

theorem right_nat (f : X ⟶ Y) :
    (f ⊗ₘ 𝟙 (𝟙_ (Graded ω))) ≫ (ρ_ Y).hom = (ρ_ X).hom ≫ f := by
  apply Map.ext
  rintro ⟨a,⟨⟩⟩ b
  change (_ ≫ (permIso _ (fun _ => mul_one _) _).hom).mat _ _ =
    ((permIso _ (fun _ => mul_one _) _).hom ≫ _).mat _ _
  erw [comp_perm, perm_comp, tensor_entry, id_entry]
  · simp; rfl
  all_goals exact fun _ => mul_one _

theorem triangle (A B : Graded ω) :
    (α_ A (𝟙_ (Graded ω)) B).hom ≫ (𝟙 A ⊗ₘ (λ_ B).hom) = (ρ_ A).hom ⊗ₘ 𝟙 B := by
  have l : Acts (λ_ B).hom (fun i : Unit × B.I => i.2) (fun _ => 1) := fun _ _ => rfl
  have r : Acts (ρ_ A).hom (fun i : A.I × Unit => i.1) (fun _ => 1) := fun _ _ => rfl
  have h := (actAssoc A _ B).comp ((actId A).tensor l)
  have k := r.tensor (actId B)
  apply Map.ext
  rintro ⟨⟨a,⟨⟩⟩,b⟩ j
  erw [h _ _, k _ _]
  simp only [id_eq, mul_one]
  erw [ω.normalized, Units.val_one]

instance : MonoidalCategory (Graded ω) :=
  MonoidalCategory.ofTensorHom tensor_id (by intros; rfl) (by intros; rfl)
    tensor_mul assoc_nat left_nat right_nat pentagon triangle

def blocks (X Y : Graded ω) : Submodule ℂ (Matrix X.I Y.I ℂ) where
  carrier := {m | ∀ i j, m i j ≠ 0 → X.deg i = Y.deg j}
  zero_mem' := by simp
  add_mem' := by
    intro x y hx hy i j hn
    by_contra ne
    exact hn (by simp [not_not.mp (mt (hx i j) ne), not_not.mp (mt (hy i j) ne)])
  smul_mem' := by
    intro c x hx i j hn
    exact hx i j (fun h => hn (by simp [h]))

def entries (X Y : Graded ω) : (X ⟶ Y) ≃ ↥(blocks X Y) where
  toFun f := ⟨f.mat,f.preserves⟩
  invFun m := ⟨m.val,m.property⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Preadditive (Graded ω) where
  homGroup X Y := (entries X Y).addCommGroup
  add_comp _ _ _ f g h := Map.ext fun i j =>
    congrArg (fun m => m i j) (Matrix.add_mul f.mat g.mat h.mat)
  comp_add _ _ _ f g h := Map.ext fun i j =>
    congrArg (fun m => m i j) (Matrix.mul_add f.mat g.mat h.mat)

instance : Linear ℂ (Graded ω) where
  homModule X Y := (entries X Y).addEquiv.module ℂ
  smul_comp _ _ _ r f g := Map.ext fun i j =>
    congrArg (fun m => m i j) (Matrix.smul_mul r f.mat g.mat)
  comp_smul _ _ _ f r g := Map.ext fun i j =>
    congrArg (fun m => m i j) (Matrix.mul_smul f.mat r g.mat)

instance : FiniteDimensional ℂ (X ⟶ Y) :=
  Module.Finite.equiv ((entries X Y).addEquiv.linearEquiv ℂ).symm

instance : MonoidalPreadditive (Graded ω) where
  whiskerLeft_zero := Map.ext fun _ _ => mul_zero _
  zero_whiskerRight := Map.ext fun _ _ => zero_mul _
  whiskerLeft_add _ _ := Map.ext fun _ _ => mul_add _ _ _
  add_whiskerRight _ _ := Map.ext fun _ _ => add_mul _ _ _

instance : MonoidalLinear ℂ (Graded ω) where
  whiskerLeft_smul X {_ _} c f := Map.ext fun i j =>
    mul_left_comm ((identity X).mat i.1 j.1) c (f.mat i.2 j.2)
  smul_whiskerRight c {_ _} f X := Map.ext fun i j =>
    mul_assoc c (f.mat i.1 j.1) ((identity X).mat i.2 j.2)

end Graded

abbrev TwistedDouble (ω : Twist G) := Center (Graded ω)

namespace TwistedDouble
open MonoidalPreadditive MonoidalLinear

def intertwiners (X Y : TwistedDouble ω) : Submodule ℂ (X.1 ⟶ Y.1) where
  carrier := {f | ∀ U, f ▷ U ≫ (Y.2.β U).hom = (X.2.β U).hom ≫ U ◁ f}
  zero_mem' := by simp
  add_mem' := by
    intro f g hf hg U
    simp [hf U,hg U]
  smul_mem' := by
    intro c f hf U
    simp [hf U]

def underlying (X Y : TwistedDouble ω) : (X ⟶ Y) ≃ ↥(intertwiners X Y) where
  toFun f := ⟨f.f,f.comm⟩
  invFun f := ⟨f.val,f.property⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Preadditive (TwistedDouble ω) where
  homGroup X Y := (underlying X Y).addCommGroup
  add_comp _ _ _ f g h := Center.ext _ _ (Preadditive.add_comp _ _ _ f.f g.f h.f)
  comp_add _ _ _ f g h := Center.ext _ _ (Preadditive.comp_add _ _ _ f.f g.f h.f)

instance : Linear ℂ (TwistedDouble ω) where
  homModule X Y := (underlying X Y).addEquiv.module ℂ
  smul_comp _ _ _ r f g := Center.ext _ _ (Linear.smul_comp _ _ _ r f.f g.f)
  comp_smul _ _ _ f r g := Center.ext _ _ (Linear.comp_smul _ _ _ f.f r g.f)

instance {X Y : TwistedDouble ω} : FiniteDimensional ℂ (X ⟶ Y) :=
  Module.Finite.equiv ((underlying X Y).addEquiv.linearEquiv ℂ).symm

instance : MonoidalPreadditive (TwistedDouble ω) where
  whiskerLeft_zero {X Y Z} := Center.ext _ _ (whiskerLeft_zero (X := X.1) (Y := Y.1) (Z := Z.1))
  zero_whiskerRight {X Y Z} := Center.ext _ _ (zero_whiskerRight (X := X.1) (Y := Y.1) (Z := Z.1))
  whiskerLeft_add {X _ _} f g := Center.ext _ _ (whiskerLeft_add (X := X.1) f.f g.f)
  add_whiskerRight {X _ _} f g := Center.ext _ _ (add_whiskerRight (X := X.1) f.f g.f)

instance : MonoidalLinear ℂ (TwistedDouble ω) where
  whiskerLeft_smul X {_ _} c f := Center.ext _ _ (whiskerLeft_smul X.1 c f.f)
  smul_whiskerRight c {_ _} f X := Center.ext _ _ (smul_whiskerRight c f.f X.1)

end TwistedDouble

namespace Twist

def conjugate (g x : G) := x⁻¹ * g * x

theorem move (g x : G) : g * x = x * conjugate g x := by
  simp [conjugate, ← mul_assoc]

theorem twice (g x y : G) : conjugate (conjugate g x) y = conjugate g (x*y) := by
  simp [conjugate, mul_assoc]

def theta (ω : Twist G) (g x y : G) : ℂˣ :=
  ω.phase g x y * ω.phase x y (conjugate g (x*y)) / ω.phase x (conjugate g x) y

private theorem theta_add {A : Type} [AddCommGroup A] (w : G → G → G → A)
    (h : ∀ a b c d, w b c d + w a (b*c) d + w a b c = w (a*b) c d + w a b (c*d))
    (g x y z : G) :
    (w g x y + w x y (conjugate g (x*y)) - w x (conjugate g x) y) +
    (w g (x*y) z + w (x*y) z (conjugate g (x*y*z)) - w (x*y) (conjugate g (x*y)) z) =
    (w (conjugate g x) y z + w y z (conjugate (conjugate g x) (y*z)) -
      w y (conjugate (conjugate g x) y) z) +
    (w g x (y*z) + w x (y*z) (conjugate g (x*(y*z))) - w x (conjugate g x) (y*z)) := by
  have h₁ := h g x y z
  have h₂ := h x (conjugate g x) y z
  have h₃ := h x y (conjugate g (x*y)) z
  have h₄ := h x y z (conjugate g (x*y*z))
  rw [move g x] at h₁
  rw [move (conjugate g x) y, twice] at h₂
  rw [move (conjugate g (x*y)) z, twice] at h₃
  rw [twice, twice, ← mul_assoc]
  linear_combination (norm := abel) h₁ - h₂ + h₃ - h₄

theorem theta_cocycle (ω : Twist G) (g x y z : G) :
    ω.theta g x y * ω.theta g (x*y) z =
      ω.theta (conjugate g x) y z * ω.theta g x (y*z) :=
  theta_add (A := Additive ℂˣ) (fun a b c => Additive.ofMul (ω.phase a b c))
    (fun a b c d => congrArg Additive.ofMul (ω.cocycle a b c d)) g x y z

theorem last_one (ω : Twist G) (x y : G) : ω.phase x y 1 = 1 := by
  simpa [ω.normalized] using ω.cocycle x y 1 1

theorem theta_one (ω : Twist G) (g x : G) : ω.theta g x 1 = 1 := by
  simp [theta,ω.last_one,ω.normalized]

variable [Fintype G] [DecidableEq G]
open Graded

def regular (ω : Twist G) : Graded ω where
  I := G × G
  deg i := conjugate i.1 i.2

def cross (Y : Graded ω) : (ω.regular.I × Y.I) ≃ (Y.I × ω.regular.I) where
  toFun i := (i.2,i.1.1,i.1.2 * Y.deg i.2)
  invFun j := ((j.2.1,j.2.2 * (Y.deg j.1)⁻¹),j.1)
  left_inv := by rintro ⟨⟨g,x⟩,y⟩; simp
  right_inv := by rintro ⟨y,g,x⟩; simp

theorem cross_deg (Y : Graded ω) (i : ω.regular.I × Y.I) :
    (ω.regular ⊗ Y).deg i = (Y ⊗ ω.regular).deg (cross Y i) := by
  change conjugate i.1.1 i.1.2 * Y.deg i.2 =
    Y.deg i.2 * conjugate i.1.1 (i.1.2 * Y.deg i.2)
  rw [move, twice]

def exchange (Y : Graded ω) : ω.regular ⊗ Y ≅ Y ⊗ ω.regular :=
  permIso (cross Y) (cross_deg Y) (fun i => ω.theta i.1.1 i.1.2 (Y.deg i.2))

theorem exchange_natural {Y Z : Graded ω} (f : Y ⟶ Z) :
    (ω.regular ◁ f) ≫ (exchange Z).hom = (exchange Y).hom ≫ (f ▷ ω.regular) := by
  apply Map.ext
  rintro ⟨⟨g,x⟩,y⟩ ⟨z,k,t⟩
  change (tensor (𝟙 ω.regular) f ≫ (exchange Z).hom).mat _ _ =
    ((exchange Y).hom ≫ tensor f (𝟙 ω.regular)).mat _ _
  unfold exchange
  dsimp only [permIso]
  erw [comp_perm, perm_comp]
  change ((𝟙 ω.regular : Map _ _).mat (g,x) (k,t * (Z.deg z)⁻¹) * f.mat y z) *
    (ω.theta k (t * (Z.deg z)⁻¹) (Z.deg z) : ℂ) =
    (ω.theta g x (Y.deg y) : ℂ) * (f.mat y z * (𝟙 ω.regular : Map _ _).mat (g,x * Y.deg y) (k,t))
  by_cases h : f.mat y z = 0
  · simp [h]
  erw [f.preserves _ _ h, id_entry, id_entry]
  have iff : (g,x) = (k,t * (Z.deg z)⁻¹) ↔ (g,x * Z.deg z) = (k,t) := by
    simp [eq_mul_inv_iff_mul_eq]
  split
  · next he =>
      have e := iff.mp he
      erw [ite_eq_left e]
      cases e
      simp [mul_comm]
  · next he =>
      erw [ite_eq_right (mt iff.mpr he)]
      simp

theorem actExchange (Y : Graded ω) : Acts (exchange Y).hom (cross Y)
    (fun i => ↑(ω.theta i.1.1 i.1.2 (Y.deg i.2))) := fun _ _ => rfl

omit [Fintype G] [DecidableEq G] in
theorem actInv (X Y Z : Graded ω) : Acts (α_ X Y Z).inv
    (fun i => ((i.1,i.2.1),i.2.2))
    (fun i => ↑((ω.phase (X.deg i.1) (Y.deg i.2.1) (Z.deg i.2.2))⁻¹)) := fun _ _ => rfl

omit [Fintype G] [DecidableEq G] in
theorem phase_cross (ω : Twist G) (g x y z : G) :
    ω.theta g x (y*z) =
      (ω.phase (conjugate g x) y z)⁻¹ * (ω.theta g x y *
        (ω.phase y (conjugate g (x*y)) z *
          (ω.theta g (x*y) z * (ω.phase y z (conjugate g (x*y*z)))⁻¹))) := by
  rw [← mul_left_cancel_iff (a := ω.theta (conjugate g x) y z), ← theta_cocycle]
  conv => rhs; lhs; unfold theta
  rw [twice, twice, ← mul_assoc x y z]
  simp [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc]

theorem exchange_monoidal (Y Z : Graded ω) :
    (exchange (Y ⊗ Z)).hom = (α_ ω.regular Y Z).inv ≫
      ((exchange Y).hom ▷ Z) ≫ (α_ Y ω.regular Z).hom ≫
      (Y ◁ (exchange Z).hom) ≫ (α_ Y Z ω.regular).inv := by
  have h := (actInv ω.regular Y Z).comp (((actExchange Y).tensor (actId Z)).comp
    ((actAssoc Y ω.regular Z).comp (((actId Y).tensor (actExchange Z)).comp
      (actInv Y Z ω.regular))))
  apply Map.ext
  rintro ⟨⟨g,x⟩,y,z⟩ j
  refine (actExchange (Y ⊗ Z) _ _).trans (Eq.trans ?_ (h _ _).symm)
  have e := congrArg (fun u : ℂˣ => (u : ℂ)) (ω.phase_cross g x (Y.deg y) (Z.deg z))
  simp only [Units.val_mul] at e
  simp only [cross, Equiv.coe_fn_mk, id_eq, one_mul, mul_one]
  have eq : ((y,z),g,x * (Y.deg y * Z.deg z)) = ((y,z),g,x * Y.deg y * Z.deg z) := by rw [mul_assoc]
  by_cases he : ((y,z),g,x * (Y.deg y * Z.deg z)) = j
  · erw [ite_eq_left he, ite_eq_left (eq.symm.trans he)]
    exact e
  · have hn : ((y,z),g,x * Y.deg y * Z.deg z) ≠ j := fun h => he (eq.trans h)
    erw [ite_eq_right he, ite_eq_right hn]

def regularObject (ω : Twist G) : TwistedDouble ω :=
  ⟨ω.regular, exchange, exchange_monoidal, exchange_natural⟩


def Transparent (X : TwistedDouble ω) : Prop :=
  ∀ Y : TwistedDouble ω, (β_ X Y).hom ≫ (β_ Y X).hom = 𝟙 _

theorem transparent_regular (X : TwistedDouble ω) (h : Transparent X) :
    (X.2.β ω.regular).hom = (exchange X.1).inv := by
  have he : (X.2.β ω.regular).hom ≫ (exchange X.1).hom = 𝟙 _ :=
    congrArg (fun f => f.f) (h ω.regularObject)
  rw [← cancel_mono (exchange X.1).hom, he, Iso.inv_hom_id]

def select (Y : Graded ω) (j : Y.I) : Y ⟶ ω.regular where
  mat := fun (k : Y.I) (r : G × G) => if k = j ∧ r = (Y.deg j,1) then 1 else 0
  preserves k r h := by
    by_cases e : k = j ∧ (r : G × G) = (Y.deg j,1)
    · rw [e.1,e.2]
      change Y.deg j = conjugate (Y.deg j) 1
      simp [conjugate]
    · exact (h (ite_eq_right e)).elim

theorem select_right (X : TwistedDouble ω) (Y : Graded ω) (j : Y.I)
    (a : X.1.I × Y.I) (r : G × G) (k : X.1.I) :
    ((X.2.β Y).hom ≫ (select Y j ▷ X.1)).mat a (r,k) =
      if r = (Y.deg j,1) then (X.2.β Y).hom.mat a (j,k) else 0 := by
  change ∑ b : Y.I × X.1.I, (X.2.β Y).hom.mat a b *
    ((if b.1 = j ∧ r = (Y.deg j,1) then (1:ℂ) else 0) *
      (if b.2 = k then 1 else 0)) = _
  rw [Finset.sum_eq_single_of_mem (j,k) (Finset.mem_univ _) (by
    rintro ⟨u,v⟩ _ ne
    by_cases h : u = j
    · subst u
      have nv : v ≠ k := fun e => ne (by rw [e])
      simp [nv]
    · simp [h])]
  simp [mul_ite]

theorem transparent_entry (X : TwistedDouble ω) (h : Transparent X) (Y : Graded ω)
    (i : X.1.I) (y j : Y.I) (g x : G) (k : X.1.I) :
    (if i = k then (1:ℂ) else 0) *
      (if y = j ∧ (g,x * X.1.deg k) = (Y.deg j,1) then 1 else 0) *
      ↑((ω.theta g x (X.1.deg k))⁻¹) =
    if (g,x) = (Y.deg j,1) then (X.2.β Y).hom.mat (i,y) (j,k) else 0 := by
  rw [← select_right X Y j (i,y) (g,x) k, ← X.2.naturality, transparent_regular X h]
  change _ = (tensor (𝟙 X.1) (select Y j) ≫ (exchange X.1).inv).mat _ _
  unfold exchange
  dsimp only [permIso]
  erw [comp_perm]
  erw [tensor_entry, id_entry]
  erw [Equiv.symm_symm, Equiv.symm_apply_apply]
  rfl

theorem transparent_degree (X : TwistedDouble ω) (h : Transparent X) (i : X.1.I) :
    X.1.deg i = 1 := by
  by_contra hn
  have t := transparent_entry X h X.1 i i i (X.1.deg i) (X.1.deg i)⁻¹ i
  simp [hn] at t

theorem transparent_flip (X : TwistedDouble ω) (h : Transparent X) (Y : Graded ω) :
    Acts (X.2.β Y).hom (fun i => (i.2,i.1)) (fun _ => 1) := by
  rintro ⟨i,y⟩ ⟨j,k⟩
  have t := transparent_entry X h Y i y j (Y.deg j) 1 k
  simp [transparent_degree X h, theta_one] at t
  rw [← t]
  change _ = if (y,i) = (j,k) then (1:ℂ) else 0
  by_cases a : y = j <;> by_cases b : i = k <;> simp [a,b]

omit [Fintype G] [DecidableEq G] in
theorem transparent_unit (ω : Twist G) : Transparent (𝟙_ (TwistedDouble ω)) := by
  intro Y
  rw [braiding_tensorUnit_left, braiding_tensorUnit_right,
    Category.assoc, Iso.inv_hom_id_assoc, Iso.hom_inv_id]

def inclusion (X : TwistedDouble ω) (h : Transparent X) (i : X.1.I) :
    (𝟙_ (TwistedDouble ω)) ⟶ X where
  f := ⟨fun _ k => if i = k then 1 else 0, fun _ k hk => by
    by_cases e : i = k
    · subst k
      exact (transparent_degree X h i).symm
    · exact (hk (ite_eq_right e)).elim⟩
  comm Y := by
    let U := 𝟙_ (TwistedDouble ω)
    let f : U.1 ⟶ X.1 := ⟨fun _ k => if i = k then 1 else 0, fun _ k hk => by
      by_cases e : i = k
      · subst k
        exact (transparent_degree X h i).symm
      · exact (hk (ite_eq_right e)).elim⟩
    have hf : Acts f (fun _ => i) (fun _ => 1) := fun _ _ => rfl
    have lhs := (hf.tensor (actId Y)).comp (transparent_flip X h Y)
    have rhs := (transparent_flip U (transparent_unit ω) Y).comp ((actId Y).tensor hf)
    apply Map.ext
    intro a b
    exact (lhs a b).trans (Eq.trans (by simp only [one_mul,id_eq]) (rhs a b).symm)

theorem nondegenerate (X : TwistedDouble ω) [Simple X] (h : Transparent X) :
    Nonempty (X ≅ 𝟙_ (TwistedDouble ω)) := by
  have hx : Nonempty X.1.I := by
    by_contra hempty
    exact id_ne_zero X (Center.ext _ _ (Map.ext fun i _ => (hempty ⟨i⟩).elim))
  obtain ⟨i⟩ := hx
  let f := inclusion X h i
  have nz : f ≠ 0 := by
    intro he
    have e := congrArg (fun m : (𝟙_ (TwistedDouble ω)) ⟶ X => m.f.mat () i) he
    change (if i = i then (1:ℂ) else 0) = 0 at e
    simp at e
  have : Mono f := by
    constructor
    intro Y a b he
    apply Center.ext
    apply Map.ext
    intro y u
    have e := congrArg (fun m : Y ⟶ X => m.f.mat y i) he
    change (∑ _k : Unit, a.f.mat y () * (if i = i then 1 else 0)) =
      ∑ _k : Unit, b.f.mat y () * (if i = i then 1 else 0) at e
    exact (by simpa using e : a.f.mat y () = b.f.mat y ())
  have := isIso_of_mono_of_ne_zero nz
  exact ⟨(asIso f).symm⟩

end Twist

namespace Graded

theorem inverse_phase (ω : Twist G) (g : G) :
    ω.phase g⁻¹ g g⁻¹ = (ω.phase g g⁻¹ g)⁻¹ := by
  have first : ω.phase 1 g g⁻¹ = 1 := by
    simpa [ω.normalized] using ω.cocycle 1 1 g g⁻¹
  apply eq_inv_of_mul_eq_one_left
  simpa [ω.normalized, ω.last_one, first] using ω.cocycle g g⁻¹ g g⁻¹

def dual (X : Graded ω) : Graded ω where
  I := X.I
  deg i := (X.deg i)⁻¹

variable {I : Type} [Fintype I] [DecidableEq I]

def family (ω : Twist G) (d : I → G) : Graded ω where
  I := I
  deg := d

theorem left_entry {X Y : Graded ω} (a : 𝟙_ (Graded ω) ⟶ X ⊗ Y)
    (b : Y ⊗ X ⟶ 𝟙_ (Graded ω)) (i j : Y.I) :
    (Y ◁ a ≫ (α_ Y X Y).inv ≫ b ▷ Y).mat (i,()) ((),j) =
    ∑ k : Y.I × X.I × Y.I, ((if i = k.1 then (1:ℂ) else 0) * a.mat () k.2) *
      (↑((ω.phase (Y.deg k.1) (X.deg k.2.1) (Y.deg k.2.2))⁻¹) *
        (b.mat (k.1,k.2.1) () * (if k.2.2 = j then 1 else 0))) := by
  change ∑ k : Y.I × X.I × Y.I, (Y ◁ a).mat (i,()) k *
    ((α_ Y X Y).inv ≫ b ▷ Y).mat k ((),j) = _
  apply Finset.sum_congr rfl
  intro k _
  erw [perm_comp, ← id_entry i k.1, ← id_entry k.2.2 j]
  · rfl
  · intro t
    exact (mul_assoc _ _ _).symm

theorem right_entry {X Y : Graded ω} (a : 𝟙_ (Graded ω) ⟶ X ⊗ Y)
    (b : Y ⊗ X ⟶ 𝟙_ (Graded ω)) (i j : X.I) :
    (a ▷ X ≫ (α_ X Y X).hom ≫ X ◁ b).mat ((),i) (j,()) =
    ∑ k : (X.I × Y.I) × X.I, (a.mat () k.1 * (if i = k.2 then (1:ℂ) else 0)) *
      (↑(ω.phase (X.deg k.1.1) (Y.deg k.1.2) (X.deg k.2)) *
        ((if k.1.1 = j then 1 else 0) * b.mat (k.1.2,k.2) ())) := by
  change ∑ k : (X.I × Y.I) × X.I, (a ▷ X).mat ((),i) k *
    ((α_ X Y X).hom ≫ X ◁ b).mat k (j,()) = _
  apply Finset.sum_congr rfl
  intro k _
  erw [perm_comp, ← id_entry i k.2, ← id_entry k.1.1 j]
  · rfl
  · intro t
    exact mul_assoc _ _ _

theorem unitor_left (X : Graded ω) (i j : X.I) :
    ((ρ_ X).hom ≫ (λ_ X).inv).mat (i,()) ((),j) = if i = j then 1 else 0 := by
  erw [perm_comp]
  · change (1:ℂ) * (if ((),i) = ((),j) then ↑((1:ℂˣ)⁻¹) else 0) = _
    simp
  · exact fun _ => mul_one _

theorem unitor_right (X : Graded ω) (i j : X.I) :
    ((λ_ X).hom ≫ (ρ_ X).inv).mat ((),i) (j,()) = if i = j then 1 else 0 := by
  erw [perm_comp]
  · change (1:ℂ) * (if (i,()) = (j,()) then ↑((1:ℂˣ)⁻¹) else 0) = _
    simp
  · exact fun _ => one_mul _

theorem snake_left (ω : Twist G) (d e : I → G) (h : ∀ i, e i = (d i)⁻¹) (i j : I) :
    (∑ k : I × I × I, ((if i = k.1 then (1:ℂ) else 0) *
      (if k.2.1 = k.2.2 then 1 else 0)) *
      (↑((ω.phase (e k.1) (d k.2.1) (e k.2.2))⁻¹) *
       ((if k.1 = k.2.1 then ↑((ω.phase (d k.1) (e k.1) (d k.1))⁻¹) else 0) *
       (if k.2.2 = j then 1 else 0)))) = if i = j then 1 else 0 := by
  rw [Finset.sum_eq_single_of_mem (i,i,i) (Finset.mem_univ _)]
  · simp [h,inverse_phase]
  · rintro ⟨x,y,z⟩ _ hn
    by_cases hi : i = x <;> by_cases hx : x = y <;> by_cases hy : y = z <;> simp_all

theorem snake_right (ω : Twist G) (d e : I → G) (i j : I) :
    (∑ k : (I × I) × I, ((if k.1.1 = k.1.2 then (1:ℂ) else 0) *
      (if i = k.2 then 1 else 0)) *
      (↑(ω.phase (d k.1.1) (e k.1.2) (d k.2)) *
       ((if k.1.1 = j then 1 else 0) *
       (if k.1.2 = k.2 then ↑((ω.phase (d k.1.2) (e k.1.2) (d k.1.2))⁻¹) else 0)))) =
      if i = j then 1 else 0 := by
  rw [Finset.sum_eq_single_of_mem ((i,i),i) (Finset.mem_univ _)]
  · by_cases he : i = j <;> simp [he]
  · rintro ⟨⟨x,y⟩,z⟩ _ hn
    by_cases hi : i = z <;> by_cases hx : x = y <;> by_cases hy : y = z <;> simp_all

set_option maxHeartbeats 800000 in
@[instance_reducible] def pair (ω : Twist G) (d e : I → G) (h : ∀ i, e i = (d i)⁻¹) :
    ExactPairing (family ω d) (family ω e) where
  coevaluation' := ⟨fun _ (j : I × I) => if j.1 = j.2 then 1 else 0, by
    suffices ∀ p : I × I, (if p.1 = p.2 then (1:ℂ) else 0) ≠ 0 → 1 = d p.1 * e p.2 from
      fun _ p => this p
    rintro ⟨i,j⟩ hn
    by_cases he : i = j <;> simp_all⟩
  evaluation' := ⟨fun (i : I × I) _ => if i.1 = i.2 then ↑((ω.phase (d i.1) (e i.1) (d i.1))⁻¹) else 0, by
    suffices ∀ p : I × I, p.1 = p.2 → e p.1 * d p.2 = 1 from
      fun p _ hn => this p (by by_contra he; exact hn (ite_eq_right he))
    rintro ⟨i,j⟩ he
    simp_all⟩
  coevaluation_evaluation' := by
    apply Map.ext
    rintro ⟨i,⟨⟩⟩ ⟨⟨⟩,j⟩
    rw [left_entry, unitor_left]
    exact snake_left ω d e h i j
  evaluation_coevaluation' := by
    apply Map.ext
    rintro ⟨⟨⟩,i⟩ ⟨j,⟨⟩⟩
    rw [right_entry, unitor_right]
    exact snake_right ω d e i j

instance : RigidCategory (Graded ω) where
  rightDual X := { rightDual := dual X, exact := pair ω X.deg (fun i => (X.deg i)⁻¹) (fun _ => rfl) }
  leftDual X := { leftDual := dual X, exact := pair ω (fun i => (X.deg i)⁻¹) X.deg (by simp) }

end Graded
end
end WeylLib.Cohomology
