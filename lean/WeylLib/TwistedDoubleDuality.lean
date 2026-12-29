import WeylLib.TwistedMatrix

/-!
# Correspondences between twisted doubles from an invertible bimodule category

A bimodule category between `Vec_G^ω` and `Vec_H^ω'` whose simple objects form
one torsor `K`, with `G` acting on the left through `p : G →* K` and `H` on the
right through `q : H →* K`, is given by three families of phases satisfying the
four mixed pentagons. It is invertible when the middle phase pairs the two
kernels perfectly. An object of `Z(Vec_G^ω)` acts on it from the left and an
object of `Z(Vec_H^ω')` from the right. A correspondence is an isomorphism of
these two bimodule endofunctors, given by a matrix at every point of `K`.

Correspondences form a braided monoidal category over both centers. The two
projections are shown to be equivalences in `TwistedDoubleDualityEquivalence`.
-/

namespace WeylLib.Cohomology.TwistedDouble

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

/-- An invertible bimodule category between two pointed fusion categories, in
skeletal form. `L`, `M` and `R` are the constraints
`(g₁ g₂) k → g₁ (g₂ k)`, `(g k) h → g (k h)` and `(k h₁) h₂ → k (h₁ h₂)`. -/
structure PointedBimodule {G H : Type} [Group G] [Group H]
    (ω : Twist G) (ω' : Twist H) (K : Type) [Group K] where
  p : G →* K
  q : H →* K
  L : G → G → K → ℂˣ
  M : G → K → H → ℂˣ
  R : K → H → H → ℂˣ
  p_surjective : Function.Surjective p
  q_surjective : Function.Surjective q
  left_one : ∀ g k, L g 1 k = 1
  right_one : ∀ k h, R k 1 h = 1
  left : ∀ g₁ g₂ g₃ k, L g₂ g₃ k * L g₁ (g₂ * g₃) k * ω.phase g₁ g₂ g₃ =
    L (g₁ * g₂) g₃ k * L g₁ g₂ (p g₃ * k)
  mixed_left : ∀ g₁ g₂ k h, M g₂ k h * M g₁ (p g₂ * k) h * L g₁ g₂ k =
    M (g₁ * g₂) k h * L g₁ g₂ (k * q h)
  mixed_right : ∀ g k h₁ h₂, R k h₁ h₂ * M g (k * q h₁) h₂ * M g k h₁ =
    R (p g * k) h₁ h₂ * M g k (h₁ * h₂)
  right : ∀ k h₁ h₂ h₃, ω'.phase h₁ h₂ h₃ * R k (h₁ * h₂) h₃ * R k h₁ h₂ =
    R (k * q h₁) h₂ h₃ * R k h₁ (h₂ * h₃)
  perfect_left : ∀ k g, p g = 1 → g ≠ 1 → ∃ h, q h = 1 ∧ M g k h ≠ 1
  perfect_right : ∀ k h, q h = 1 → h ≠ 1 → ∃ g, p g = 1 ∧ M g k h ≠ 1

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}

namespace PointedBimodule
variable (B : PointedBimodule ω ω' K)

lemma one_left (g : G) (k : K) : B.L 1 g k = 1 := by
  have a := B.left 1 1 g k
  have f : ω.phase 1 1 g = 1 := by simp [ω.normalized]
  simpa [f, B.left_one] using a

lemma one_right (k : K) (h : H) : B.R k h 1 = 1 := by
  have a := B.right k h 1 1
  simpa [ω'.normalized, B.right_one] using a

lemma one_mid (k : K) (h : H) : B.M 1 k h = 1 := by
  simpa [B.left_one] using B.mixed_left 1 1 k h

lemma mid_one (g : G) (k : K) : B.M g k 1 = 1 := by
  simpa [B.right_one] using B.mixed_right g k 1 1

/-- Scalar on the product of two correspondences. -/
def join (k : K) (x x' : G) (y y' : H) : ℂˣ :=
  B.L x x' k * (B.M x k y')⁻¹ * B.R k y y'

private lemma join_left_add {A : Type} [AddCommGroup A]
    (w : G → G → G → A) (L : G → G → K → A) (M : G → K → H → A) (R : K → H → H → A)
    (p : G →* K) (q : H →* K)
    (h₁ : ∀ a b c k, L b c k + L a (b * c) k + w a b c = L (a * b) c k + L a b (p c * k))
    (h₂ : ∀ a b k h, M b k h + M a (p b * k) h + L a b k = M (a * b) k h + L a b (k * q h))
    (h₃ : ∀ g k a b, R k a b + M g (k * q a) b + M g k a = R (p g * k) a b + M g k (a * b))
    (g x x' u v : G) (y y' : H) (k : K) (xg : x * g = g * u) (xg' : x' * g = g * v)
    (hu : p u * k = k * q y) (hv : p v * k = k * q y') :
    (L x x' (p g * k) + -M x (p g * k) y' + R (p g * k) y y') +
        (-(L x g k + M g k y) + -(L x' g k + M g k y')) + (L g u k + L g v k) =
      -(L (x * x') g k + M g k (y * y')) +
        ((w x x' g + -w x g v + w g u v) + L g (u * v) k + (L u v k + -M u k y' + R k y y')) := by
  have a := h₁ x x' g k
  have b := h₁ x g v k
  have c := h₁ g u v k
  have d := h₂ x g k y'
  have e := h₂ g u k y'
  have f := h₃ g k y y'
  rw [xg'] at a
  rw [xg, hv] at b
  rw [hv] at c
  rw [xg] at d
  rw [hu] at e
  linear_combination (norm := abel) -a + b - c - d + e - f

lemma join_left (g x x' u v : G) (y y' : H) (k : K) (xg : x * g = g * u) (xg' : x' * g = g * v)
    (hu : B.p u * k = k * B.q y) (hv : B.p v * k = k * B.q y') :
    B.join (B.p g * k) x x' y y' *
        ((B.L x g k * B.M g k y)⁻¹ * (B.L x' g k * B.M g k y')⁻¹) * (B.L g u k * B.L g v k) =
      (B.L (x * x') g k * B.M g k (y * y'))⁻¹ *
        ((ω.phase x x' g * (ω.phase x g v)⁻¹ * ω.phase g u v) * B.L g (u * v) k *
          B.join k u v y y') :=
  join_left_add (A := Additive ℂˣ) (fun a b c => .ofMul (ω.phase a b c))
    (fun a b k => .ofMul (B.L a b k)) (fun a k b => .ofMul (B.M a k b))
    (fun k a b => .ofMul (B.R k a b)) B.p B.q
    (fun a b c k => congrArg Additive.ofMul (B.left a b c k))
    (fun a b k h => congrArg Additive.ofMul (B.mixed_left a b k h))
    (fun g k a b => congrArg Additive.ofMul (B.mixed_right g k a b))
    g x x' u v y y' k xg xg' hu hv

private lemma join_right_add {A : Type} [AddCommGroup A]
    (w : H → H → H → A) (L : G → G → K → A) (M : G → K → H → A) (R : K → H → H → A)
    (p : G →* K) (q : H →* K)
    (h₂ : ∀ a b k h, M b k h + M a (p b * k) h + L a b k = M (a * b) k h + L a b (k * q h))
    (h₃ : ∀ g k a b, R k a b + M g (k * q a) b + M g k a = R (p g * k) a b + M g k (a * b))
    (h₄ : ∀ k a b c, w a b c + R k (a * b) c + R k a b = R (k * q a) b c + R k a (b * c))
    (h y y' u v : H) (x x' : G) (k : K) (yh : u * h = h * y) (yh' : v * h = h * y')
    (hu : p x * k = k * q u) (hv : p x' * k = k * q v) :
    (L x x' (k * q h) + -M x (k * q h) y' + R (k * q h) y y') +
        (-(M x k h + R k h y) + -(M x' k h + R k h y')) + (R k u h + R k v h) =
      -(M (x * x') k h + R k h (y * y')) +
        ((w u v h + -w u h y' + w h y y') + R k (u * v) h + (L x x' k + -M x k v + R k u v)) := by
  have a := h₂ x x' k h
  have b := h₃ x k v h
  have c := h₃ x k h y'
  have d := h₄ k u v h
  have e := h₄ k u h y'
  have f := h₄ k h y y'
  rw [hv] at a
  rw [yh', hu] at b
  rw [hu] at c
  rw [yh'] at d
  rw [yh] at e
  linear_combination (norm := abel) -a + b - c - d + e - f

lemma join_right (h y y' u v : H) (x x' : G) (k : K) (yh : u * h = h * y)
    (yh' : v * h = h * y') (hu : B.p x * k = k * B.q u) (hv : B.p x' * k = k * B.q v) :
    B.join (k * B.q h) x x' y y' *
        ((B.M x k h * B.R k h y)⁻¹ * (B.M x' k h * B.R k h y')⁻¹) * (B.R k u h * B.R k v h) =
      (B.M (x * x') k h * B.R k h (y * y'))⁻¹ *
        ((ω'.phase u v h * (ω'.phase u h y')⁻¹ * ω'.phase h y y') * B.R k (u * v) h *
          B.join k x x' u v) :=
  join_right_add (A := Additive ℂˣ) (fun a b c => .ofMul (ω'.phase a b c))
    (fun a b k => .ofMul (B.L a b k)) (fun a k b => .ofMul (B.M a k b))
    (fun k a b => .ofMul (B.R k a b)) B.p B.q
    (fun a b k h => congrArg Additive.ofMul (B.mixed_left a b k h))
    (fun g k a b => congrArg Additive.ofMul (B.mixed_right g k a b))
    (fun k a b c => congrArg Additive.ofMul (B.right k a b c))
    h y y' u v x x' k yh yh' hu hv

private lemma join_assoc_add {A : Type} [AddCommGroup A]
    (w : G → G → G → A) (w' : H → H → H → A)
    (L : G → G → K → A) (M : G → K → H → A) (R : K → H → H → A)
    (p : G →* K) (q : H →* K)
    (h₁ : ∀ a b c k, L b c k + L a (b * c) k + w a b c = L (a * b) c k + L a b (p c * k))
    (h₂ : ∀ a b k h, M b k h + M a (p b * k) h + L a b k = M (a * b) k h + L a b (k * q h))
    (h₃ : ∀ g k a b, R k a b + M g (k * q a) b + M g k a = R (p g * k) a b + M g k (a * b))
    (h₄ : ∀ k a b c, w' a b c + R k (a * b) c + R k a b = R (k * q a) b c + R k a (b * c))
    (a b c : G) (d e f : H) (k : K)
    (hd : p a * k = k * q d) (he : p b * k = k * q e) (hf : p c * k = k * q f) :
    (L (a * b) c k + -M (a * b) k f + R k (d * e) f) + (L a b k + -M a k e + R k d e) +
        w' d e f =
      w a b c + ((L a (b * c) k + -M a k (e * f) + R k d (e * f)) +
        (L b c k + -M b k f + R k e f)) := by
  have r := h₁ a b c k
  have s := h₂ a b k f
  have t := h₃ a k e f
  have u := h₄ k d e f
  rw [hf] at r
  rw [he] at s
  rw [hd] at t
  linear_combination (norm := abel) -r + s - t + u

lemma join_assoc (a b c : G) (d e f : H) (k : K)
    (hd : B.p a * k = k * B.q d) (he : B.p b * k = k * B.q e) (hf : B.p c * k = k * B.q f) :
    B.join k (a * b) c (d * e) f * B.join k a b d e * ω'.phase d e f =
      ω.phase a b c * (B.join k a (b * c) d (e * f) * B.join k b c e f) :=
  join_assoc_add (A := Additive ℂˣ) (fun a b c => .ofMul (ω.phase a b c))
    (fun a b c => .ofMul (ω'.phase a b c))
    (fun a b k => .ofMul (B.L a b k)) (fun a k b => .ofMul (B.M a k b))
    (fun k a b => .ofMul (B.R k a b)) B.p B.q
    (fun a b c k => congrArg Additive.ofMul (B.left a b c k))
    (fun a b k h => congrArg Additive.ofMul (B.mixed_left a b k h))
    (fun g k a b => congrArg Additive.ofMul (B.mixed_right g k a b))
    (fun k a b c => congrArg Additive.ofMul (B.right k a b c)) a b c d e f k hd he hf

/-- A natural transformation from the action of `X` on the left to the action
of `Y` on the right, as functors on the bimodule category. -/
structure Intertwiner (X : TwistedDouble ω) (Y : TwistedDouble ω') where
  φ : K → Matrix X.1.I Y.1.I ℂ
  graded : ∀ k i j, φ k i j ≠ 0 → B.p (X.1.deg i) * k = k * B.q (Y.1.deg j)
  left : ∀ g k i j, φ (B.p g * k) i j =
    ((B.L (X.1.deg i) g k * B.M g k (Y.1.deg j))⁻¹ : ℂˣ) *
      ∑ r, act X g i r * (B.L g (X.1.deg r) k * φ k r j)
  right : ∀ k h i j, φ (k * B.q h) i j =
    ((B.M (X.1.deg i) k h * B.R k h (Y.1.deg j))⁻¹ : ℂˣ) *
      ∑ r, φ k i r * (B.R k (Y.1.deg r) h * act Y h r j)

/-- An isomorphism between the left action of `X` and the right action of `Y`
on the bimodule category, compatible with both module structures. -/
structure Correspondence (X : TwistedDouble ω) (Y : TwistedDouble ω') extends
    B.Intertwiner X Y where
  ψ : K → Matrix Y.1.I X.1.I ℂ
  hom_inv : ∀ k, φ k * ψ k = 1
  inv_hom : ∀ k, ψ k * φ k = 1

namespace Correspondence
variable {B} {X X' : TwistedDouble ω} {Y Y' : TwistedDouble ω'}

/-- The product of two correspondences. -/
def tensor (C : B.Correspondence X Y) (C' : B.Correspondence X' Y') :
    B.Correspondence (X ⊗ X') (Y ⊗ Y') where
  φ k i j := B.join k (X.1.deg i.1) (X'.1.deg i.2) (Y.1.deg j.1) (Y'.1.deg j.2) *
    (C.φ k i.1 j.1 * C'.φ k i.2 j.2)
  ψ k j i := ((B.join k (X.1.deg i.1) (X'.1.deg i.2) (Y.1.deg j.1) (Y'.1.deg j.2))⁻¹ : ℂˣ) *
    (C.ψ k j.1 i.1 * C'.ψ k j.2 i.2)
  hom_inv k := by
    ext ⟨a, b⟩ ⟨c, d⟩
    change ∑ r : Y.1.I × Y'.1.I, _ = _
    rw [Fintype.sum_prod_type_right]
    have inner (s : Y'.1.I) : (∑ r : Y.1.I,
        ((B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r) (Y'.1.deg s) : ℂ) *
          (C.φ k a r * C'.φ k b s)) *
        (((B.join k (X.1.deg c) (X'.1.deg d) (Y.1.deg r) (Y'.1.deg s))⁻¹ : ℂˣ) *
          (C.ψ k r c * C'.ψ k s d))) =
        ((B.L (X.1.deg a) (X'.1.deg b) k * (B.M (X.1.deg a) k (Y'.1.deg s))⁻¹ *
          (B.L (X.1.deg c) (X'.1.deg d) k * (B.M (X.1.deg c) k (Y'.1.deg s))⁻¹)⁻¹ : ℂˣ) : ℂ) *
          (C.φ k * C.ψ k) a c * (C'.φ k b s * C'.ψ k s d) := by
      rw [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro r _
      have e : B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r) (Y'.1.deg s) *
          (B.join k (X.1.deg c) (X'.1.deg d) (Y.1.deg r) (Y'.1.deg s))⁻¹ =
          B.L (X.1.deg a) (X'.1.deg b) k * (B.M (X.1.deg a) k (Y'.1.deg s))⁻¹ *
          (B.L (X.1.deg c) (X'.1.deg d) k * (B.M (X.1.deg c) k (Y'.1.deg s))⁻¹)⁻¹ := by
        simp only [join, mul_inv]
        rw [mul_mul_mul_comm, mul_inv_cancel, mul_one]
      rw [← e, Units.val_mul]
      ring
    refine (Finset.sum_congr rfl fun s _ => inner s).trans ?_
    rw [C.hom_inv, Matrix.one_apply]
    change _ = if (a, b) = (c, d) then (1 : ℂ) else 0
    by_cases h : a = c
    · subst c
      simp only [ite_true, mul_one, mul_inv_rev, inv_inv]
      have e (s : Y'.1.I) : B.L (X.1.deg a) (X'.1.deg b) k * (B.M (X.1.deg a) k (Y'.1.deg s))⁻¹ *
          (B.M (X.1.deg a) k (Y'.1.deg s) * (B.L (X.1.deg a) (X'.1.deg d) k)⁻¹) =
          B.L (X.1.deg a) (X'.1.deg b) k * (B.L (X.1.deg a) (X'.1.deg d) k)⁻¹ := by
        rw [mul_assoc, inv_mul_cancel_left]
      simp only [e, ← Finset.mul_sum]
      rw [← Matrix.mul_apply, C'.hom_inv, Matrix.one_apply]
      by_cases h : b = d
      · subst d; simp
      · simp [h]
    · simp [h]
  inv_hom k := by
    ext ⟨a, b⟩ ⟨c, d⟩
    change ∑ r : X.1.I × X'.1.I, _ = _
    rw [Fintype.sum_prod_type]
    have inner (r : X.1.I) : (∑ s : X'.1.I,
        (((B.join k (X.1.deg r) (X'.1.deg s) (Y.1.deg a) (Y'.1.deg b))⁻¹ : ℂˣ) *
          (C.ψ k a r * C'.ψ k b s)) *
        ((B.join k (X.1.deg r) (X'.1.deg s) (Y.1.deg c) (Y'.1.deg d) : ℂ) *
          (C.φ k r c * C'.φ k s d))) =
        (((B.R k (Y.1.deg a) (Y'.1.deg b) * (B.M (X.1.deg r) k (Y'.1.deg b))⁻¹)⁻¹ *
          (B.R k (Y.1.deg c) (Y'.1.deg d) * (B.M (X.1.deg r) k (Y'.1.deg d))⁻¹) : ℂˣ) : ℂ) *
          (C'.ψ k * C'.φ k) b d * (C.ψ k a r * C.φ k r c) := by
      rw [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro s _
      have e : (B.join k (X.1.deg r) (X'.1.deg s) (Y.1.deg a) (Y'.1.deg b))⁻¹ *
          B.join k (X.1.deg r) (X'.1.deg s) (Y.1.deg c) (Y'.1.deg d) =
          (B.R k (Y.1.deg a) (Y'.1.deg b) * (B.M (X.1.deg r) k (Y'.1.deg b))⁻¹)⁻¹ *
          (B.R k (Y.1.deg c) (Y'.1.deg d) * (B.M (X.1.deg r) k (Y'.1.deg d))⁻¹) := by
        simp only [join, mul_inv_rev, inv_inv]
        have t (l m r m' r' : ℂˣ) : r⁻¹ * (m * l⁻¹) * (l * m' * r') = m * r⁻¹ * (r' * m') := by
          rw [show l * m' * r' = l * (r' * m') by ac_rfl, ← mul_assoc r⁻¹, mul_assoc _ l⁻¹,
            inv_mul_cancel_left, mul_comm r⁻¹]
        exact t _ _ _ _ _
      rw [← e, Units.val_mul]
      ring
    refine (Finset.sum_congr rfl fun s _ => inner s).trans ?_
    rw [C'.inv_hom, Matrix.one_apply]
    change _ = if (a, b) = (c, d) then (1 : ℂ) else 0
    by_cases h : b = d
    · subst d
      simp only [ite_true, mul_one, mul_inv_rev, inv_inv]
      have e (r : X.1.I) : B.M (X.1.deg r) k (Y'.1.deg b) * (B.R k (Y.1.deg a) (Y'.1.deg b))⁻¹ *
          (B.R k (Y.1.deg c) (Y'.1.deg b) * (B.M (X.1.deg r) k (Y'.1.deg b))⁻¹) =
          (B.R k (Y.1.deg a) (Y'.1.deg b))⁻¹ * B.R k (Y.1.deg c) (Y'.1.deg b) := by
        rw [mul_comm (B.M _ _ _), mul_assoc, ← mul_assoc (B.M _ _ _), mul_comm (B.M _ _ _),
          mul_assoc, mul_inv_cancel, mul_one]
      simp only [e, ← Finset.mul_sum]
      rw [← Matrix.mul_apply, C.inv_hom, Matrix.one_apply]
      by_cases h : a = c
      · subst c; simp
      · simp [h]
    · simp [h]
  graded k i j h := by
    have a := C.graded k i.1 j.1 (left_ne_zero_of_mul (right_ne_zero_of_mul h))
    have b := C'.graded k i.2 j.2 (right_ne_zero_of_mul (right_ne_zero_of_mul h))
    change B.p (X.1.deg i.1 * X'.1.deg i.2) * k = k * B.q (Y.1.deg j.1 * Y'.1.deg j.2)
    rw [map_mul, map_mul, mul_assoc, b, ← mul_assoc, a, mul_assoc]
  left g k := by
    rintro ⟨a, b⟩ ⟨c, d⟩
    change _ = ((B.L (X.1.deg a * X'.1.deg b) g k * B.M g k (Y.1.deg c * Y'.1.deg d))⁻¹ : ℂˣ) *
      ∑ r : X.1.I × X'.1.I, act (X ⊗ X') g (a, b) r *
        (B.L g (X.1.deg r.1 * X'.1.deg r.2) k * _)
    rw [C.left, C'.left, Fintype.sum_prod_type]
    have pull (α β γ : ℂ) (S T : ℂ) : α * (β * S * (γ * T)) = α * (β * γ) * (S * T) := by ring
    rw [pull, Finset.sum_mul_sum, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    rw [act_tensor]
    by_cases hr : act X g a r = 0
    · simp [hr]
    by_cases hs : act X' g b s = 0
    · simp [hs]
    by_cases hc : C.φ k r c = 0
    · simp [hc]
    by_cases hd : C'.φ k s d = 0
    · simp [hd]
    have ur := shifted X g a r hr
    have us := shifted X' g b s hs
    have xg : X.1.deg a * g = g * X.1.deg r := by rw [ur]; exact move _ _
    have xg' : X'.1.deg b * g = g * X'.1.deg s := by rw [us]; exact move _ _
    have e := congrArg (fun u : ℂˣ => (u : ℂ)) (B.join_left g _ _ _ _ _ _ k xg xg'
      (C.graded k r c hc) (C'.graded k s d hd))
    rw [ur, us] at e
    simp only [gamma, ur, us, Units.val_mul] at e ⊢
    linear_combination (act X g a r * act X' g b s * C.φ k r c * C'.φ k s d) * e
  right k h := by
    rintro ⟨a, b⟩ ⟨c, d⟩
    change _ = ((B.M (X.1.deg a * X'.1.deg b) k h * B.R k h (Y.1.deg c * Y'.1.deg d))⁻¹ : ℂˣ) *
      ∑ r : Y.1.I × Y'.1.I, _ *
        (B.R k (Y.1.deg r.1 * Y'.1.deg r.2) h * act (Y ⊗ Y') h r (c, d))
    rw [C.right, C'.right, Fintype.sum_prod_type]
    have pull (α β γ : ℂ) (S T : ℂ) : α * (β * S * (γ * T)) = α * (β * γ) * (S * T) := by ring
    rw [pull, Finset.sum_mul_sum, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    rw [act_tensor]
    by_cases hr : act Y h r c = 0
    · simp [hr]
    by_cases hs : act Y' h s d = 0
    · simp [hs]
    by_cases hc : C.φ k a r = 0
    · simp [hc]
    by_cases hd : C'.φ k b s = 0
    · simp [hd]
    have ur := shifted Y h r c hr
    have us := shifted Y' h s d hs
    have yh : Y.1.deg r * h = h * Y.1.deg c := by rw [ur]; exact move _ _
    have yh' : Y'.1.deg s * h = h * Y'.1.deg d := by rw [us]; exact move _ _
    have e := congrArg (fun u : ℂˣ => (u : ℂ)) (B.join_right h _ _ _ _ _ _ k yh yh'
      (C.graded k a r hc) (C'.graded k b s hd))
    rw [ur, us] at e
    simp only [gamma, ur, us, Units.val_mul] at e ⊢
    linear_combination (act Y h r c * act Y' h s d * C.φ k a r * C'.φ k b s) * e

lemma act_unit (g : G) : act (𝟙_ (TwistedDouble ω)) g () () = 1 := by
  change ((λ_ (line ω g)).hom ≫ (ρ_ (line ω g)).inv).mat ((), ()) ((), ()) = 1
  erw [perm_comp]
  · change (1 : ℂ) * (if ((), ()) = ((), ()) then (1 : ℂ) else 0) = 1
    simp
  · exact fun _ => one_mul _

variable (B) in
/-- The unit correspondence. -/
def unit : B.Correspondence (𝟙_ (TwistedDouble ω)) (𝟙_ (TwistedDouble ω')) where
  φ _ _ _ := 1
  ψ _ _ _ := 1
  hom_inv _ := by
    ext ⟨⟩ ⟨⟩
    change ∑ _ : Unit, (1 : ℂ) * 1 = 1
    simp
  inv_hom _ := by
    ext ⟨⟩ ⟨⟩
    change ∑ _ : Unit, (1 : ℂ) * 1 = 1
    simp
  graded k _ _ _ := by
    change B.p 1 * k = k * B.q 1
    simp
  left g k := by
    rintro ⟨⟩ ⟨⟩
    change (1 : ℂ) = ((B.L 1 g k * B.M g k 1)⁻¹ : ℂˣ) *
      ∑ r : Unit, act (𝟙_ (TwistedDouble ω)) g () r * (B.L g 1 k * 1)
    rw [Finset.sum_eq_single_of_mem () (Finset.mem_univ _) (fun _ _ h => (h rfl).elim), act_unit]
    simp [B.one_left, B.mid_one, B.left_one]
  right k h := by
    rintro ⟨⟩ ⟨⟩
    change (1 : ℂ) = ((B.M 1 k h * B.R k h 1)⁻¹ : ℂˣ) *
      ∑ r : Unit, 1 * (B.R k 1 h * act (𝟙_ (TwistedDouble ω')) h r ())
    rw [Finset.sum_eq_single_of_mem () (Finset.mem_univ _) (fun _ _ h => (h rfl).elim), act_unit]
    simp [B.one_right, B.one_mid, B.right_one]

end Correspondence
end PointedBimodule
end
end WeylLib.Cohomology.TwistedDouble
