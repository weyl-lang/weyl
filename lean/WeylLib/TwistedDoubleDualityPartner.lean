import WeylLib.TwistedDoubleDualityConstruct

/-!
# The partner of a central object

From a basis of joint eigenvectors at the base point, the left constraint gives
the matrix at every point of `K`, and the right constraint at the base point
gives the action of `H`. Eigenvalues determine how `H` moves degrees.
-/

namespace WeylLib.Cohomology.TwistedDouble.PointedBimodule

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}
  (B : PointedBimodule ω ω' K)

lemma turn_unit (X : TwistedDouble ω) (g : G) (k : K) :
    ∃ m, B.turn X g k * m = 1 ∧ m * B.turn X g k = 1 := by
  let m := weight X.1 (fun x => (B.L g x k)⁻¹) * undo X g * weight X.1 (fun x => B.L x g k)
  have e : B.turn X g k * m = 1 := by
    rw [turn]
    simp only [m, Matrix.mul_assoc]
    rw [← Matrix.mul_assoc (weight X.1 _) (weight X.1 _), weight_cancel, Matrix.one_mul,
      ← Matrix.mul_assoc (act X g), act_undo, Matrix.one_mul, weight_cancel']
  exact ⟨m, e, mul_eq_one_comm.mp e⟩

namespace Frame
variable {B} {X : TwistedDouble ω} (F : B.Frame X)

lemma cancel {I : Type} {m n : Matrix F.V.I I ℂ} (h : F.φ * m = F.φ * n) : m = n := by
  rw [← Matrix.one_mul m, ← F.inv_hom, Matrix.mul_assoc, h, ← Matrix.mul_assoc, F.inv_hom,
    Matrix.one_mul]

/-- The matrix at `p g`, transported from the base point by `g`. -/
def spread (g : G) : Matrix X.1.I F.V.I ℂ :=
  B.turn X g 1 * F.φ * weight F.V (fun y => (B.M g 1 y)⁻¹)

lemma spread_weight (g : G) : F.spread g * weight F.V (B.M g 1) = B.turn X g 1 * F.φ := by
  rw [spread, Matrix.mul_assoc, weight_cancel', Matrix.mul_one]

lemma spread_mul (a b : G) :
    B.turn X a (B.p b) * F.spread b = F.spread (a * b) * weight F.V (B.M a (B.p b)) := by
  have key (i : X.1.I) (j : F.V.I) :
      (B.turn X a (B.p b) * B.turn X b 1 * F.φ) i j * B.L a b 1 =
        (B.turn X (a * b) 1 * F.φ) i j * B.L a b (B.q (F.V.deg j)) := by
    rw [Matrix.mul_apply, Matrix.mul_apply, Finset.sum_mul, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro r _
    by_cases z : F.φ r j = 0
    · simp [z]
    have t := B.turn_mul X a b 1 i r
    rw [mul_one, mul_one, F.graded r j z] at t
    linear_combination F.φ r j * t
  ext i j
  rw [spread, ← Matrix.mul_assoc, ← Matrix.mul_assoc, mul_weight, mul_weight, spread, mul_weight]
  have m := B.mixed_left a b 1 (F.V.deg j)
  rw [mul_one, one_mul] at m
  have m' := congrArg (fun u : ℂˣ => (u : ℂ)) (show
    B.L a b (B.q (F.V.deg j)) * (B.M b 1 (F.V.deg j))⁻¹ =
      (B.M (a * b) 1 (F.V.deg j))⁻¹ * B.M a (B.p b) (F.V.deg j) * B.L a b 1 by
    rw [mul_inv_eq_iff_eq_mul, mul_assoc, mul_assoc, eq_inv_mul_iff_mul_eq, ← m]
    ac_rfl)
  simp only [Units.val_mul] at m'
  apply mul_right_cancel₀ (Units.ne_zero (B.L a b 1))
  linear_combination (((B.M b 1 (F.V.deg j))⁻¹ : ℂˣ) : ℂ) * key i j +
    (B.turn X (a * b) 1 * F.φ) i j * m'

lemma spread_one : F.spread 1 = F.φ := by
  rw [spread, turn_one, Matrix.one_mul]
  ext i j
  rw [mul_weight, B.one_mid, inv_one, Units.val_one, mul_one]

lemma weight_injective {I : Type} [Fintype I] (V : Graded ω') (c : H → ℂˣ) {m n : Matrix I V.I ℂ}
    (h : m * weight V c = n * weight V c) : m = n := by
  have d := congrArg (· * weight V (fun y => (c y)⁻¹)) h
  simpa only [Matrix.mul_assoc, weight_cancel, Matrix.mul_one] using d

lemma spread_kernel (g : G) (a : B.p.ker) : F.spread (g * a) = F.spread g := by
  apply weight_injective F.V (B.M g 1)
  have one : F.spread a = F.φ := by
    rw [spread, F.eigen, Matrix.mul_assoc, weight_cancel, Matrix.mul_one]
  have e := F.spread_mul g a
  rw [MonoidHom.mem_ker.mp a.2, one] at e
  rw [← e, spread_weight]

lemma spread_eq {a b : G} (h : B.p a = B.p b) : F.spread a = F.spread b := by
  have e := F.spread_kernel b ⟨b⁻¹ * a, by simp [MonoidHom.mem_ker, h]⟩
  rwa [mul_inv_cancel_left] at e

/-- The matrix at every point of `K`. -/
def full (k : K) : Matrix X.1.I F.V.I ℂ := F.spread (Function.surjInv B.p_surjective k)

lemma full_p (g : G) : F.full (B.p g) = F.spread g :=
  F.spread_eq (Function.surjInv_eq B.p_surjective _)

lemma full_one : F.full 1 = F.φ := by rw [← map_one B.p, full_p, spread_one]

lemma full_turn (g : G) (k : K) :
    B.turn X g k * F.full k = F.full (B.p g * k) * weight F.V (B.M g k) := by
  obtain ⟨a, rfl⟩ := B.p_surjective k
  rw [← map_mul, full_p, full_p, spread_mul]

lemma full_inverse (k : K) : ∃ m : Matrix F.V.I X.1.I ℂ, F.full k * m = 1 ∧ m * F.full k = 1 := by
  obtain ⟨g, rfl⟩ := B.p_surjective k
  obtain ⟨u, h, h'⟩ := B.turn_unit X g 1
  refine ⟨weight F.V (B.M g 1) * F.ψ * u, ?_, ?_⟩
  · rw [full_p, ← Matrix.mul_assoc, ← Matrix.mul_assoc, spread_weight, Matrix.mul_assoc _ F.φ,
      F.hom_inv, Matrix.mul_one, h]
  · rw [full_p, spread]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc u, h', Matrix.one_mul, ← Matrix.mul_assoc F.ψ, F.inv_hom,
      Matrix.one_mul, weight_cancel]

lemma full_graded (k : K) (i : X.1.I) (j : F.V.I) (h : F.full k i j ≠ 0) :
    B.p (X.1.deg i) * k = k * B.q (F.V.deg j) := by
  obtain ⟨g, rfl⟩ := B.p_surjective k
  rw [full_p, spread, mul_weight] at h
  obtain ⟨r, _, hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
    ∑ r, B.turn X g 1 i r * F.φ r j ≠ 0 from left_ne_zero_of_mul h)
  have e := congrArg B.p (B.turn_shifted X g 1 i r (left_ne_zero_of_mul hr))
  rw [map_mul, map_mul, F.graded r j (right_ne_zero_of_mul hr)] at e
  exact e

/-- The right constraint at the base point. -/
def shift (h : H) : Matrix F.V.I F.V.I ℂ :=
  F.ψ * (weight X.1 (fun x => B.M x 1 h) * F.full (B.q h))

lemma shift_mul (h : H) : F.φ * F.shift h = weight X.1 (fun x => B.M x 1 h) * F.full (B.q h) := by
  rw [shift, ← Matrix.mul_assoc, F.hom_inv, Matrix.one_mul]

/-- The kernel of `p` acts on the translated matrix by the conjugated degree. -/
lemma shift_eigen (a : B.p.ker) (h : H) :
    weight F.V (B.M a 1) * F.shift h =
      F.shift h * weight F.V (fun y => B.M a 1 (h * y * h⁻¹)) := by
  apply F.cancel
  rw [← Matrix.mul_assoc, ← F.eigen, Matrix.mul_assoc, shift_mul, ← Matrix.mul_assoc F.φ, shift_mul]
  ext i m
  have t := congrFun₂ (F.full_turn a (B.q h)) i m
  rw [MonoidHom.mem_ker.mp a.2, one_mul, mul_weight] at t
  rw [mul_weight, weight_left, ← Matrix.mul_assoc, Matrix.mul_apply]
  let y := F.V.deg m
  have term (r : X.1.I) : (B.turn X a 1 * weight X.1 (fun x => B.M x 1 h)) i r *
      F.full (B.q h) r m * B.M a (B.q (h * y * h⁻¹)) h =
      (B.M a 1 h * B.M (X.1.deg i) 1 h : ℂˣ) *
        (B.turn X a (B.q h) i r * F.full (B.q h) r m) := by
    rw [mul_weight]
    by_cases z : F.full (B.q h) r m = 0
    · simp [z]
    have g := F.full_graded (B.q h) r m z
    have g' : B.p (X.1.deg r) = B.q (h * y * h⁻¹) := by
      rw [map_mul, map_mul, map_inv, eq_mul_inv_iff_mul_eq, g]
    have s := B.turn_shift X a 1 h i r
    rw [one_mul, mul_one, mul_one, MonoidHom.mem_ker.mp a.2, g'] at s
    simp only [Units.val_mul]
    linear_combination -F.full (B.q h) r m * s
  apply mul_right_cancel₀ (Units.ne_zero (B.M a (B.q (h * y * h⁻¹)) h))
  rw [Finset.sum_mul, Finset.sum_congr rfl fun r _ => term r, ← Finset.mul_sum,
    ← Matrix.mul_apply, t]
  have a₁ := B.mixed_right a 1 h y
  have a₂ := B.mixed_right a 1 (h * y * h⁻¹) h
  rw [MonoidHom.mem_ker.mp a.2, one_mul, one_mul, mul_assoc] at a₁ a₂
  rw [inv_mul_cancel_right] at a₂
  have c := congrArg (fun u : ℂˣ => (u : ℂ))
    ((mul_left_cancel a₁).trans (mul_left_cancel a₂).symm)
  simp only [Units.val_mul] at c ⊢
  change _ * (F.full (B.q h) i m * (B.M a (B.q h) y : ℂ)) =
    _ * (B.M a 1 (h * y * h⁻¹) : ℂ) * _
  linear_combination (B.M (X.1.deg i) 1 h : ℂ) * F.full (B.q h) i m * c

lemma shift_degree (h : H) (j m : F.V.I) (hn : F.shift h j m ≠ 0) :
    F.V.deg j * h = h * F.V.deg m := by
  rw [← eq_mul_inv_iff_mul_eq]
  apply B.separate_right 1
  · obtain ⟨r, _, hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ r, F.ψ j r * (weight X.1 (fun x => B.M x 1 h) * F.full (B.q h)) r m ≠ 0 from hn)
    have b := right_ne_zero_of_mul hr
    rw [weight_left] at b
    have g := F.full_graded (B.q h) r m (right_ne_zero_of_mul b)
    have s : B.p (X.1.deg r) = B.q (F.V.deg j) := by
      classical
      let D : Matrix X.1.I X.1.I ℂ := Matrix.diagonal fun s =>
        if B.p (X.1.deg s) = B.p (X.1.deg r) then 1 else 0
      let E : Matrix F.V.I F.V.I ℂ := Matrix.diagonal fun s =>
        if B.q (F.V.deg s) = B.p (X.1.deg r) then 1 else 0
      have c : D * F.φ = F.φ * E := by
        ext u v
        rw [Matrix.diagonal_mul, Matrix.mul_diagonal]
        by_cases z : F.φ u v = 0
        · simp [z]
        rw [F.graded u v z, mul_comm]
      have d : F.ψ * D = E * F.ψ := by
        calc
          _ = F.ψ * (D * F.φ) * F.ψ := by
            rw [Matrix.mul_assoc, Matrix.mul_assoc D, F.hom_inv, Matrix.mul_one]
          _ = _ := by rw [c, ← Matrix.mul_assoc, F.inv_hom, Matrix.one_mul]
      have e := congrFun₂ d j r
      rw [Matrix.mul_diagonal, Matrix.diagonal_mul, ite_eq_left rfl, mul_one] at e
      by_contra ne
      rw [ite_eq_right (Ne.symm ne), zero_mul] at e
      exact left_ne_zero_of_mul hr e
    rw [map_mul, map_mul, map_inv, eq_mul_inv_iff_mul_eq, ← s, g]
  · intro a ha
    have e := congrFun₂ (F.shift_eigen ⟨a, ha⟩ h) j m
    rw [mul_weight, weight_left, mul_comm] at e
    exact Units.ext (mul_left_cancel₀ hn e)

/-- The action of `H` forced by the right constraint. -/
def move (h : H) : Matrix F.V.I F.V.I ℂ :=
  weight F.V (fun y => (B.R 1 y h)⁻¹) * F.shift h * weight F.V (B.R 1 h)

lemma move_entry (h : H) (j m : F.V.I) : F.move h j m =
    ((B.R 1 (F.V.deg j) h)⁻¹ : ℂˣ) * F.shift h j m * B.R 1 h (F.V.deg m) := by
  rw [move, mul_weight, weight_left]

lemma move_degree (h : H) (j m : F.V.I) (hn : F.move h j m ≠ 0) :
    F.V.deg j * h = h * F.V.deg m := by
  rw [move_entry] at hn
  exact F.shift_degree h j m (right_ne_zero_of_mul (left_ne_zero_of_mul hn))

/-- The right constraint at any point of `K`. -/
def carry (k : K) (h : H) : Matrix F.V.I F.V.I ℂ :=
  weight F.V (fun y => B.R k y h) * F.move h * weight F.V (fun y => (B.R k h y)⁻¹)

lemma carry_entry (k : K) (h : H) (j m : F.V.I) : F.carry k h j m =
    B.R k (F.V.deg j) h * F.move h j m * ((B.R k h (F.V.deg m))⁻¹ : ℂˣ) := by
  rw [carry, mul_weight, weight_left]

lemma carry_one (h : H) : F.carry 1 h = F.shift h := by
  ext j m
  rw [carry_entry, move_entry]
  have a : (B.R 1 (F.V.deg j) h : ℂ) * ((B.R 1 (F.V.deg j) h)⁻¹ : ℂˣ) = 1 := by
    rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
  have b : (B.R 1 h (F.V.deg m) : ℂ) * ((B.R 1 h (F.V.deg m))⁻¹ : ℂˣ) = 1 := by
    rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
  linear_combination F.shift h j m * a +
    (B.R 1 (F.V.deg j) h : ℂ) * ((B.R 1 (F.V.deg j) h)⁻¹ : ℂˣ) * F.shift h j m * b

private lemma full_carry_scalar (g : G) (h y y' : H) (e : y * h = h * y') :
    (B.M g 1 y)⁻¹ * (B.R (B.p g) y h * (B.R 1 y h)⁻¹ * B.R 1 h y' * (B.R (B.p g) h y')⁻¹) =
      B.M g (B.q y) h * (B.M g 1 h * B.M g (B.q h) y')⁻¹ := by
  have a := B.mixed_right g 1 y h
  have b := B.mixed_right g 1 h y'
  rw [mul_one, one_mul] at a b
  rw [e] at a
  generalize B.M g 1 (h * y') = c at a b
  generalize B.R (B.p g) y h = r at a ⊢
  generalize B.R (B.p g) h y' = s at b ⊢
  have a' : r = B.R 1 y h * B.M g (B.q y) h * B.M g 1 y * c⁻¹ := by
    rw [eq_mul_inv_iff_mul_eq, a]
  have b' : s = B.R 1 h y' * B.M g (B.q h) y' * B.M g 1 h * c⁻¹ := by
    rw [eq_mul_inv_iff_mul_eq, b]
  rw [a', b']
  apply Units.ext
  push_cast
  field_simp

/-- The right constraint holds at every point of `K`. -/
lemma full_carry (k : K) (h : H) :
    F.full k * F.carry k h = weight X.1 (fun x => B.M x k h) * F.full (k * B.q h) := by
  obtain ⟨g, rfl⟩ := B.p_surjective k
  ext i m
  let y := F.V.deg m
  let c : ℂˣ := B.M g (B.q (h * y * h⁻¹)) h * (B.M g 1 h * B.M g (B.q h) y)⁻¹
  trans (c : ℂ) * (B.turn X g 1 * (F.φ * F.shift h)) i m
  · rw [full_p, spread, ← Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_apply, Matrix.mul_apply,
      Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [weight_left, ← carry_one, carry_entry, carry_entry]
    by_cases z : F.move h j m = 0
    · simp [z]
    have d := F.move_degree h j m z
    have s := congrArg (fun u : ℂˣ => (u : ℂ)) (full_carry_scalar (B := B) g h _ _ d)
    have hy : F.V.deg j = h * y * h⁻¹ := eq_mul_inv_iff_mul_eq.mpr d
    have r : (B.R 1 (F.V.deg j) h : ℂ) * ((B.R 1 (F.V.deg j) h)⁻¹ : ℂˣ) = 1 := by
      rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
    have r' : (B.R 1 h (F.V.deg m) : ℂ) * ((B.R 1 h (F.V.deg m))⁻¹ : ℂˣ) = 1 := by
      rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
    simp only [c, ← hy, y]
    simp only [Units.val_mul] at s ⊢
    generalize (B.turn X g 1 * F.φ) i j = T
    push_cast at s r r' ⊢
    field_simp at s ⊢
    linear_combination T * s
  · rw [shift_mul, ← Matrix.mul_assoc, Matrix.mul_apply, weight_left, Finset.mul_sum]
    have w := congrFun₂ (F.full_turn g (B.q h)) i m
    rw [mul_weight] at w
    have term (r : X.1.I) : (c : ℂ) * ((B.turn X g 1 * weight X.1 (fun x => B.M x 1 h)) i r *
        F.full (B.q h) r m) = (B.M (X.1.deg i) (B.p g) h * (B.M g (B.q h) y)⁻¹ : ℂˣ) *
          (B.turn X g (B.q h) i r * F.full (B.q h) r m) := by
      rw [mul_weight]
      by_cases z : F.full (B.q h) r m = 0
      · simp [z]
      have g₁ := F.full_graded (B.q h) r m z
      have g₂ : B.p (X.1.deg r) = B.q (h * y * h⁻¹) := by
        rw [map_mul, map_mul, map_inv, eq_mul_inv_iff_mul_eq, g₁]
      have s := B.turn_shift X g 1 h i r
      rw [one_mul, mul_one, mul_one, g₂] at s
      simp only [c]
      push_cast
      field_simp
      linear_combination -s
    rw [Finset.sum_congr rfl fun r _ => term r, ← Finset.mul_sum, ← Matrix.mul_apply, w]
    simp only [y]
    push_cast
    field_simp

private lemma theta_scalar_add {A : Type} [AddCommGroup A]
    (w : H → H → H → A) (R : K → H → H → A) (q : H →* K)
    (h₄ : ∀ k a b c, w a b c + R k (a * b) c + R k a b = R (k * q a) b c + R k a (b * c))
    (y a b : H) :
    (R (q y) a b + -R 1 a b) + (R 1 y (a * b) + -R 1 (a * b) (conjugate y (a * b))) =
      (w y a b + w a b (conjugate y (a * b)) - w a (conjugate y a) b) +
        (R 1 y a + -R 1 a (conjugate y a) +
          (R (q a) (conjugate y a) b + -R (q a) b (conjugate y (a * b)))) := by
  have r := h₄ 1 y a b
  have s := h₄ 1 a b (conjugate y (a * b))
  have t := h₄ 1 a (conjugate y a) b
  rw [one_mul] at r s t
  rw [Twist.move y a] at r
  rw [Twist.move (conjugate y a) b, twice] at t
  linear_combination (norm := abel) -r - s + t

private lemma theta_scalar (y a b : H) :
    (B.R (B.q y) a b * (B.R 1 a b)⁻¹) *
        (B.R 1 y (a * b) * (B.R 1 (a * b) (conjugate y (a * b)))⁻¹) =
      ω'.theta y a b * (B.R 1 y a * (B.R 1 a (conjugate y a))⁻¹ *
        (B.R (B.q a) (conjugate y a) b * (B.R (B.q a) b (conjugate y (a * b)))⁻¹)) :=
  theta_scalar_add (A := Additive ℂˣ) (fun a b c => .ofMul (ω'.phase a b c))
    (fun k a b => .ofMul (B.R k a b)) B.q
    (fun k a b c => congrArg Additive.ofMul (B.right k a b c)) y a b

lemma carry_mul (a b : H) : F.carry 1 a * F.carry (B.q a) b =
    weight F.V (fun y => B.R (B.q y) a b * (B.R 1 a b)⁻¹) * F.carry 1 (a * b) := by
  apply F.cancel
  have one := F.full_carry 1 a
  have two := F.full_carry (B.q a) b
  have three := F.full_carry 1 (a * b)
  rw [full_one, one_mul] at one three
  rw [← Matrix.mul_assoc F.φ, one, Matrix.mul_assoc (weight X.1 _), two, ← Matrix.mul_assoc F.φ]
  have c : F.φ * weight F.V (fun y => B.R (B.q y) a b * (B.R 1 a b)⁻¹) =
      weight X.1 (fun x => B.R (B.p x) a b * (B.R 1 a b)⁻¹) * F.φ := by
    ext i j
    rw [mul_weight, weight_left]
    by_cases z : F.φ i j = 0
    · simp [z]
    rw [F.graded i j z, mul_comm]
  rw [c, Matrix.mul_assoc _ F.φ, three, map_mul]
  ext i j
  rw [weight_left, weight_left, weight_left, weight_left, ← mul_assoc, ← mul_assoc]
  congr 1
  have m := B.mixed_right (X.1.deg i) 1 a b
  rw [mul_one, one_mul] at m
  rw [← Units.val_mul, ← Units.val_mul]
  congr 1
  rw [mul_right_comm, eq_mul_inv_iff_mul_eq, ← m]
  ac_rfl

lemma move_one : F.move 1 = 1 := by
  have e : F.shift 1 = 1 := by
    apply F.cancel
    rw [shift_mul, map_one, full_one, Matrix.mul_one]
    ext i j
    rw [weight_left, B.mid_one, Units.val_one, one_mul]
  ext i j
  rw [move_entry, e, B.one_right, B.right_one]
  simp

/-- The partner of `X` as a projective representation graded by `H`. -/
def rep : MatrixRep ω' where
  V := F.V
  M := F.move
  preserves h i j hn := mul_left_cancel ((F.move_degree h i j hn).symm.trans (Twist.move _ _))
  one := F.move_one
  projective a b i j := by
    let y := F.V.deg i
    have e := congrFun₂ (F.carry_mul a b) i j
    rw [weight_left, carry_entry, Matrix.mul_apply] at e
    have term (r : F.V.I) : F.carry 1 a i r * F.carry (B.q a) b r j =
        (B.R 1 y a * (B.R 1 a (conjugate y a))⁻¹ *
          (B.R (B.q a) (conjugate y a) b * (B.R (B.q a) b (conjugate y (a * b)))⁻¹) : ℂˣ) *
          (F.move a i r * F.move b r j) := by
      rw [carry_entry, carry_entry]
      by_cases z : F.move a i r = 0
      · simp [z]
      by_cases z' : F.move b r j = 0
      · simp [z']
      have hr : F.V.deg r = conjugate y a :=
        mul_left_cancel ((F.move_degree a i r z).symm.trans (Twist.move _ _))
      have hj : F.V.deg j = conjugate y (a * b) := by
        rw [← twice, ← hr]
        exact mul_left_cancel ((F.move_degree b r j z').symm.trans (Twist.move _ _))
      rw [hr, hj]
      simp only [Units.val_mul, y]
      ring
    rw [Finset.sum_congr rfl fun r _ => term r, ← Finset.mul_sum, ← Matrix.mul_apply] at e
    have s := congrArg (fun u : ℂˣ => (u : ℂ)) (theta_scalar (B := B) y a b)
    generalize B.R 1 y a * (B.R 1 a (conjugate y a))⁻¹ *
      (B.R (B.q a) (conjugate y a) b * (B.R (B.q a) b (conjugate y (a * b)))⁻¹) = c at e s
    apply mul_left_cancel₀ (Units.ne_zero c)
    rw [e]
    by_cases z : F.move (a * b) i j = 0
    · simp [z]
    have hj : F.V.deg j = conjugate y (a * b) :=
      mul_left_cancel ((F.move_degree (a * b) i j z).symm.trans (Twist.move _ _))
    rw [hj]
    simp only [Units.val_mul] at s ⊢
    change _ = (c : ℂ) * ((ω'.theta y a b : ℂ) * _)
    linear_combination F.move (a * b) i j * s

lemma act_rep (h : H) : act F.rep.obj h = F.move h := by
  ext i j
  exact F.rep.act_eq h i j

/-- The correspondence between `X` and its partner. -/
def correspondence : B.Correspondence X F.rep.obj where
  φ := F.full
  ψ k := (F.full_inverse k).choose
  hom_inv k := (F.full_inverse k).choose_spec.1
  inv_hom k := (F.full_inverse k).choose_spec.2
  graded := F.full_graded
  left g k := fun i (j : F.V.I) => by
    have e := congrFun₂ (F.full_turn g k) i j
    rw [mul_weight, Matrix.mul_apply] at e
    change _ = (((B.L (X.1.deg i) g k * B.M g k (F.V.deg j))⁻¹ : ℂˣ) : ℂ) * _
    change _ = F.full (B.p g * k) i j * (B.M g k (F.V.deg j) : ℂ) at e
    apply mul_right_cancel₀ (Units.ne_zero (B.M g k (F.V.deg j)))
    rw [← e, Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro r _
    rw [turn_entry]
    change _ = (((B.L (X.1.deg i) g k * B.M g k (F.V.deg j))⁻¹ : ℂˣ) : ℂ) * _ * _
    push_cast
    field_simp
  right k h := fun i (j : F.V.I) => by
    have e := congrFun₂ (F.full_carry k h) i j
    rw [weight_left, Matrix.mul_apply] at e
    apply mul_left_cancel₀ (Units.ne_zero (B.M (X.1.deg i) k h))
    rw [← e]
    change _ = _ * (((B.M (X.1.deg i) k h * B.R k h (F.V.deg j))⁻¹ : ℂˣ) *
      ∑ r : F.V.I, F.full k i r * (B.R k (F.V.deg r) h * act F.rep.obj h r j))
    rw [act_rep, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    rw [carry_entry]
    push_cast
    field_simp

end Frame

variable [Fintype G] [Fintype H]

instance : (Pair.left B).EssSurj where
  mem_essImage X := by
    classical
    obtain ⟨F⟩ := B.frame X
    exact ⟨⟨X, F.rep.obj, F.correspondence⟩, ⟨Iso.refl _⟩⟩

instance : (Pair.left B).IsEquivalence where

end
end WeylLib.Cohomology.TwistedDouble.PointedBimodule
