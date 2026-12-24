import WeylLib.TwistedSimple
import Mathlib.CategoryTheory.Monoidal.Rigid.Braided

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

theorem first_one (ω : Twist G) (x y : G) : ω.phase 1 x y = 1 := by
  simpa [ω.normalized] using ω.cocycle 1 1 x y

theorem conj_inv (g x : G) : conjugate g⁻¹ x = (conjugate g x)⁻¹ := by
  simp [conjugate,mul_assoc]

private theorem scalar_rules {A : Type} [AddCommGroup A] (w : G → G → G → A)
    (h : ∀ a b c d, w b c d + w a (b*c) d + w a b c = w (a*b) c d + w a b (c*d))
    (n : ∀ a b, w 1 a b = 0) (m : ∀ a b, w a 1 b = 0) (l : ∀ a b, w a b 1 = 0)
    (g x y : G) :
    let t := fun a b c => w a b c + w b c (conjugate a (b*c)) - w b (conjugate a b) c
    let u := fun a b c => w a b c + -w a c (conjugate b c) + w c (conjugate a c) (conjugate b c)
    let d := fun a => w a a⁻¹ a
    (u g g⁻¹ x + u (conjugate g x) (conjugate g x)⁻¹ y + t g x y + t g⁻¹ x y =
      u g g⁻¹ (x*y)) ∧
    (u g⁻¹ g x + d g = u g g⁻¹ x + d (conjugate g x)) := by
  dsimp only
  have a := h g g⁻¹ x y
  have b := h g x (conjugate g⁻¹ x) y
  have c := h g x y (conjugate g⁻¹ (x*y))
  have e := h x (conjugate g x) (conjugate g⁻¹ x) y
  have f := h x (conjugate g x) y (conjugate g⁻¹ (x*y))
  have k := h x y (conjugate g (x*y)) (conjugate g⁻¹ (x*y))
  have r := h g g⁻¹ g x
  have s := h g g⁻¹ x (conjugate g x)
  have v := h g x (conjugate g⁻¹ x) (conjugate g x)
  have z := h x (conjugate g x) (conjugate g⁻¹ x) (conjugate g x)
  have i (a b c : G) : conjugate a b * c = c * conjugate a (b*c) := by
    rw [move (conjugate a b),twice]
  rw [move g⁻¹ x] at a s
  rw [move g x] at b c r v
  rw [i] at b
  rw [i g⁻¹ x y] at e
  rw [i g x y] at f
  simp only [conj_inv,twice,mul_inv_cancel,inv_mul_cancel,n,m,l] at *
  constructor
  · linear_combination (norm := abel) a - b + c + e - f + k
  · linear_combination (norm := abel) r - s + v - z

theorem scalars (ω : Twist G) (g x y : G) :
    (gamma ω g g⁻¹ x * gamma ω (conjugate g x) (conjugate g x)⁻¹ y *
      ω.theta g x y * ω.theta g⁻¹ x y = gamma ω g g⁻¹ (x*y)) ∧
    (gamma ω g⁻¹ g x * ω.phase g g⁻¹ g =
      gamma ω g g⁻¹ x * ω.phase (conjugate g x) (conjugate g x)⁻¹ (conjugate g x)) :=
  scalar_rules (A := Additive ℂˣ) (fun a b c => Additive.ofMul (ω.phase a b c))
    (fun a b c d => congrArg Additive.ofMul (ω.cocycle a b c d))
    (fun a b => congrArg Additive.ofMul (first_one ω a b))
    (fun a b => congrArg Additive.ofMul (ω.normalized a b))
    (fun a b => congrArg Additive.ofMul (ω.last_one a b)) g x y

def scale (ω : Twist G) (g x : G) := (gamma ω g g⁻¹ x)⁻¹

def dualAct (X : TwistedDouble ω) (x : G) : Matrix X.1.I X.1.I ℂ :=
  fun i j => ↑(scale ω (X.1.deg i) x) * undo X x j i

theorem undo_mul (X : TwistedDouble ω) (x y : G) (i j : X.1.I) :
    (undo X y * undo X x) j i =
      undo X (x*y) j i * ↑((ω.theta (X.1.deg i) x y)⁻¹) := by
  let D : Matrix X.1.I X.1.I ℂ := Matrix.diagonal fun k => ↑(ω.theta (X.1.deg k) x y)
  have p : act X x * act X y = D * act X (x*y) := by
    ext a b
    rw [projective,Matrix.diagonal_mul]
  have t : undo X y * undo X x * D = undo X (x*y) := by
    calc
      _ = undo X y * undo X x * D * (act X (x*y) * undo X (x*y)) := by
        rw [act_undo,Matrix.mul_one]
      _ = _ := by
        rw [Matrix.mul_assoc _ D, ← Matrix.mul_assoc D, ← p, Matrix.mul_assoc (act X x),
          Matrix.mul_assoc (undo X y),← Matrix.mul_assoc (undo X x),
          mul_eq_one_comm.mp (act_undo X x),Matrix.one_mul,← Matrix.mul_assoc,
          mul_eq_one_comm.mp (act_undo X y),Matrix.one_mul]
  rw [← t, Matrix.mul_diagonal, mul_assoc, ← Units.val_mul, mul_inv_cancel, Units.val_one,mul_one]

theorem dual_projective (X : TwistedDouble ω) (x y : G) (i j : X.1.I) :
    (dualAct X x * dualAct X y) i j =
      ↑(ω.theta (X.1.deg i)⁻¹ x y) * dualAct X (x*y) i j := by
  let g := X.1.deg i
  calc
    _ = ↑(scale ω g x * scale ω (conjugate g x) y) * (undo X y * undo X x) j i := by
      rw [Matrix.mul_apply,Matrix.mul_apply,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      by_cases h : undo X x k i = 0
      · simp [dualAct,h]
      simp only [dualAct,undo_shift X x _ _ h,Units.val_mul,g]
      ring
    _ = _ := by
      rw [undo_mul]
      have t : scale ω g x * scale ω (conjugate g x) y * (ω.theta g x y)⁻¹ =
          ω.theta g⁻¹ x y * scale ω g (x*y) := by
        simp only [scale, ← (scalars ω g x y).1,mul_inv_rev]
        simp [mul_comm,mul_left_comm]
      rw [mul_comm (undo X (x*y) j i),← mul_assoc,← Units.val_mul,t,Units.val_mul,mul_assoc]
      rfl

def dualUndo (X : TwistedDouble ω) (x : G) : Matrix X.1.I X.1.I ℂ :=
  fun i j => act X x j i * ↑((scale ω (X.1.deg j) x)⁻¹)

theorem dual_inverse (X : TwistedDouble ω) (x : G) :
    dualAct X x * dualUndo X x = 1 := by
  ext i j
  calc
    _ = ↑(scale ω (X.1.deg i) x) * (act X x * undo X x) j i *
        ↑((scale ω (X.1.deg j) x)⁻¹) := by
      rw [Matrix.mul_apply,Matrix.mul_apply,Finset.mul_sum,Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro k _
      simp only [dualAct,dualUndo]
      ring
    _ = _ := by
      rw [act_undo, Matrix.one_apply, Matrix.one_apply]
      by_cases h : i = j <;> simp [h,Ne.symm]

theorem dual_shift (X : TwistedDouble ω) (x : G) (i j : X.1.I) (h : dualAct X x i j ≠ 0) :
    (X.1.deg j)⁻¹ = conjugate (X.1.deg i)⁻¹ x := by
  rw [undo_shift X x j i (right_ne_zero_of_mul h),conj_inv]

def half (X : TwistedDouble ω) (U : Graded ω) : dual X.1 ⊗ U ⟶ U ⊗ dual X.1 where
  mat (i : X.1.I × U.I) (j : U.I × X.1.I) :=
    if i.2 = j.1 then dualAct X (U.deg i.2) i.1 j.2 else 0
  preserves i j h := by
    change (X.1.deg i.1)⁻¹ * U.deg i.2 = U.deg j.1 * (X.1.deg j.2)⁻¹
    by_cases e : i.2 = j.1
    · have t : dualAct X (U.deg i.2) i.1 j.2 ≠ 0 := fun hz => h (by simp [hz])
      erw [dual_shift X _ _ _ t,← e,move]
    · exact (h (ite_eq_right e)).elim

def unhalf (X : TwistedDouble ω) (U : Graded ω) : U ⊗ dual X.1 ⟶ dual X.1 ⊗ U where
  mat (i : U.I × X.1.I) (j : X.1.I × U.I) :=
    if i.1 = j.2 then dualUndo X (U.deg i.1) i.2 j.1 else 0
  preserves i j h := by
    change U.deg i.1 * (X.1.deg i.2)⁻¹ = (X.1.deg j.1)⁻¹ * U.deg j.2
    by_cases e : i.1 = j.2
    · have t : dualUndo X (U.deg i.1) i.2 j.1 ≠ 0 := fun hz => h (by simp [hz])
      erw [shifted X _ j.1 i.2 (left_ne_zero_of_mul t),← e,← conj_inv,← move]
    · exact (h (ite_eq_right e)).elim


def dualBraid (X : TwistedDouble ω) (U : Graded ω) : dual X.1 ⊗ U ≅ U ⊗ dual X.1 where
  hom := half X U
  inv := unhalf X U
  hom_inv_id := by
    apply Map.ext
    rintro ⟨i,y⟩ ⟨j,z⟩
    change X.1.I at i j
    change (∑ r : U.I × X.1.I, (if y = r.1 then dualAct X (U.deg y) i r.2 else 0) *
      (if r.1 = z then dualUndo X (U.deg r.1) r.2 j else 0)) =
      (1 : Matrix (X.1.I × U.I) (X.1.I × U.I) ℂ) (i,y) (j,z)
    by_cases e : y = z
    · subst z
      simpa [Fintype.sum_prod_type,ite_mul,mul_ite,Matrix.one_apply,Matrix.mul_apply] using
        congrArg (fun m : Matrix X.1.I X.1.I ℂ => m i j) (dual_inverse X (U.deg y))
    · simp [Fintype.sum_prod_type,ite_mul,mul_ite,e]
  inv_hom_id := by
    apply Map.ext
    rintro ⟨y,i⟩ ⟨z,j⟩
    change X.1.I at i j
    change (∑ r : X.1.I × U.I, (if y = r.2 then dualUndo X (U.deg y) i r.1 else 0) *
      (if r.2 = z then dualAct X (U.deg r.2) r.1 j else 0)) =
      (1 : Matrix (U.I × X.1.I) (U.I × X.1.I) ℂ) (y,i) (z,j)
    by_cases e : y = z
    · subst z
      simpa [Fintype.sum_prod_type,ite_mul,mul_ite,Matrix.one_apply,Matrix.mul_apply] using
        congrArg (fun m : Matrix X.1.I X.1.I ℂ => m i j) (mul_eq_one_comm.mp (dual_inverse X (U.deg y)))
    · simp [Fintype.sum_prod_type,ite_mul,mul_ite,e]

theorem half_natural (X : TwistedDouble ω) {U V : Graded ω} (f : U ⟶ V) :
    (dual X.1 ◁ f) ≫ half X V = half X U ≫ (f ▷ dual X.1) := by
  apply Map.ext
  rintro ⟨i,y⟩ ⟨z,j⟩
  change X.1.I at i j
  change (∑ r : X.1.I × V.I, ((if i = r.1 then (1:ℂ) else 0) * f.mat y r.2) *
    (if r.2 = z then dualAct X (V.deg r.2) r.1 j else 0)) =
    ∑ r : U.I × X.1.I, (if y = r.1 then dualAct X (U.deg y) i r.2 else 0) *
      (f.mat r.1 z * (if r.2 = j then (1:ℂ) else 0))
  simp [Fintype.sum_prod_type,ite_mul,mul_ite]
  by_cases h : f.mat y z = 0
  · simp [h]
  rw [f.preserves y z h,mul_comm]

theorem half_scalar (X : TwistedDouble ω) (x y : G) (i j : X.1.I) :
    ↑(ω.phase (X.1.deg i)⁻¹ x y) * (dualAct X (x*y) i j *
      ↑(ω.phase x y (X.1.deg j)⁻¹)) =
    ∑ k, dualAct X x i k * (↑(ω.phase x (X.1.deg k)⁻¹ y) * dualAct X y k j) := by
  symm
  calc
    _ = ↑(ω.phase x (conjugate (X.1.deg i)⁻¹ x) y) * (dualAct X x * dualAct X y) i j := by
      rw [Matrix.mul_apply, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      by_cases h : dualAct X x i k = 0
      · simp [h]
      rw [dual_shift X x i k h,mul_left_comm]
    _ = _ := by
      rw [dual_projective]
      by_cases h : dualAct X (x*y) i j = 0
      · simp [h]
      rw [dual_shift X (x*y) i j h,theta]
      simp only [Units.val_div_eq_div_val,Units.val_mul]
      field_simp

theorem half_hex (X : TwistedDouble ω) (U V : Graded ω) :
    (α_ (dual X.1) U V).hom ≫ half X (U ⊗ V) ≫ (α_ U V (dual X.1)).hom =
      (half X U ▷ V) ≫ (α_ U (dual X.1) V).hom ≫ (U ◁ half X V) := by
  apply Map.ext
  rintro ⟨⟨i,y⟩,z⟩ ⟨b,c,j⟩
  change X.1.I at i j
  erw [assoc_before,assoc_after]
  have step (a : U.I) (k : X.1.I) (d : V.I) :
      ((α_ U (dual X.1) V).hom ≫ (U ◁ half X V)).mat ((a,k),d) (b,c,j) =
        ↑(ω.phase (U.deg a) (X.1.deg k)⁻¹ (V.deg d)) *
          ((if a = b then (1:ℂ) else 0) *
            (if d = c then dualAct X (V.deg d) k j else 0)) := by
    erw [assoc_before]; rfl
  change ↑(ω.phase (X.1.deg i)⁻¹ (U.deg y) (V.deg z)) *
    ((if (y,z) = (b,c) then dualAct X (U.deg y * V.deg z) i j else 0) *
      ↑(ω.phase (U.deg b) (V.deg c) (X.1.deg j)⁻¹)) =
    ∑ r : (U.I × X.1.I) × V.I, ((if y = r.1.1 then dualAct X (U.deg y) i r.1.2 else 0) *
       (if z = r.2 then (1:ℂ) else 0)) *
       ((α_ U (dual X.1) V).hom ≫ (U ◁ half X V)).mat r (b,c,j)
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type]
  simp only [ite_mul,mul_ite,zero_mul,mul_zero,mul_one,Finset.sum_ite_eq,
    Finset.mem_univ,ite_true]
  conv =>
    rhs
    arg 2
    ext k
    arg 2
    ext t
    erw [step]
  by_cases hb : y = b <;> by_cases hc : z = c <;>
    simp [hb,hc,half_scalar]

def dualObject (X : TwistedDouble ω) : TwistedDouble ω := ⟨dual X.1,{
  β := dualBraid X
  naturality := half_natural X
  monoidal := by
    intro U V
    dsimp only [dualBraid]
    rw [← cancel_epi (α_ (dual X.1) U V).hom, Iso.hom_inv_id_assoc, ← cancel_mono (α_ U V (dual X.1)).hom]
    simpa only [Category.assoc,Iso.inv_hom_id,Category.comp_id] using (half_hex X U V) }⟩

theorem dual_entry (X : TwistedDouble ω) (x : G) (i j : X.1.I) :
    act (dualObject X) x i j = dualAct X x i j := rfl

theorem cup_sum (X : TwistedDouble ω) (x : G) (i j : X.1.I) :
    (∑ k : X.1.I, act (X ⊗ dualObject X) x (k,k) (i,j)) = if i = j then 1 else 0 := by
  calc
    _ = (undo X x * act X x) j i := by
      apply Finset.sum_congr rfl
      intro k _
      erw [act_tensor X (dualObject X), dual_entry]
      change ↑(gamma ω (X.1.deg k) (X.1.deg k)⁻¹ x) *
        (act X x k i * (↑((gamma ω (X.1.deg k) (X.1.deg k)⁻¹ x)⁻¹) * undo X x j k)) = _
      simp only [Units.val_inv_eq_inv_val]
      field_simp
    _ = _ := by rw [mul_eq_one_comm.mp (act_undo X x),Matrix.one_apply]; simp [eq_comm]

def weight (ω : Twist G) (g : G) : ℂ := ↑((ω.phase g g⁻¹ g)⁻¹)

theorem cap_scale (ω : Twist G) (g x : G) :
    ↑(gamma ω g⁻¹ g x) * ↑(scale ω g x) * weight ω (conjugate g x) = weight ω g := by
  have h := congrArg (fun u : ℂˣ => (u : ℂ)) (scalars ω g x 1).2
  simp only [Units.val_mul] at h
  simp only [scale,weight, Units.val_inv_eq_inv_val]
  field_simp
  exact h

theorem cap_sum (X : TwistedDouble ω) (x : G) (i j : X.1.I) :
    (∑ k : X.1.I, act (dualObject X ⊗ X) x (i,j) (k,k) * weight ω (X.1.deg k)) =
      if i = j then weight ω (X.1.deg i) else 0 := by
  calc
    _ = weight ω (X.1.deg i) * (act X x * undo X x) j i := by
      rw [Matrix.mul_apply, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      erw [act_tensor (dualObject X) X, dual_entry]
      change ↑(gamma ω (X.1.deg i)⁻¹ (X.1.deg j) x) *
        (dualAct X x i k * act X x j k) * weight ω (X.1.deg k) = _
      by_cases hi : undo X x k i = 0
      · simp [dualAct,hi]
      by_cases hj : act X x j k = 0
      · simp [hj]
      have he : X.1.deg j = X.1.deg i := by
        have e := (shifted X x j k hj).symm.trans (undo_shift X x k i hi)
        simpa [conjugate] using e
      rw [he,undo_shift X x k i hi,dualAct]
      conv => rhs; lhs; rw [← cap_scale ω (X.1.deg i) x]
      ring
    _ = _ := by rw [act_undo,Matrix.one_apply]; simp [eq_comm,mul_ite]

variable [Fintype G] [DecidableEq G]

theorem unit_act (ω : Twist G) (x : G) : act (𝟙_ (TwistedDouble ω)) x = 1 := by
  ext i j
  change Unit at i j
  cases i
  cases j
  exact (transparent_flip _ (transparent_unit ω) (line ω x) ((),()) ((),())).trans rfl

def cup (X : TwistedDouble ω) : 𝟙_ (TwistedDouble ω) ⟶ X ⊗ dualObject X where
  f := η_ X.1 (X.1ᘁ)
  comm := (commute _ _ _).mpr (by
    intro x
    rw [unit_act,Matrix.one_mul]
    ext ⟨⟩ ⟨i,j⟩
    change X.1.I at i j
    change (∑ r : X.1.I × X.1.I, (if r.1 = r.2 then (1:ℂ) else 0) *
      act (X ⊗ dualObject X) x r (i,j)) = if i = j then 1 else 0
    simp [Fintype.sum_prod_type, ite_mul]
    exact cup_sum X x i j)

def cap (X : TwistedDouble ω) : dualObject X ⊗ X ⟶ 𝟙_ (TwistedDouble ω) where
  f := ε_ X.1 (X.1ᘁ)
  comm := (commute _ _ _).mpr (by
    intro x
    rw [unit_act,Matrix.mul_one]
    ext ⟨i,j⟩ ⟨⟩
    change X.1.I at i j
    change (if i = j then weight ω (X.1.deg i) else 0) =
      ∑ r : X.1.I × X.1.I, act (dualObject X ⊗ X) x (i,j) r *
        (if r.1 = r.2 then weight ω (X.1.deg r.1) else 0)
    simp [Fintype.sum_prod_type, mul_ite]
    exact (cap_sum X x i j).symm)

set_option maxHeartbeats 800000 in
@[instance_reducible] def rightDual (X : TwistedDouble ω) : HasRightDual X where
  rightDual := dualObject X
  exact := {
    coevaluation' := cup X
    evaluation' := cap X
    coevaluation_evaluation' := by
      apply Center.ext
      simp only [Center.comp_f,Center.associator_inv_f,Center.leftUnitor_inv_f]
      exact ExactPairing.coevaluation_evaluation X.1 (X.1ᘁ)
    evaluation_coevaluation' := by
      apply Center.ext
      simp only [Center.comp_f,Center.rightUnitor_inv_f]
      exact ExactPairing.evaluation_coevaluation X.1 (X.1ᘁ) }

instance : RigidCategory (TwistedDouble ω) := by
  letI : RightRigidCategory (TwistedDouble ω) := { rightDual := rightDual }
  exact BraidedCategory.rigidCategoryOfRightRigidCategory

end
end WeylLib.Cohomology.TwistedDouble
