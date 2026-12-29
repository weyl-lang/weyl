import WeylLib.TwistedDoubleDualityMonoidal

/-!
# Both projections of the category of correspondences are fully faithful

The matrix at the base point of `K` diagonalizes the action of the kernel of
`p` and moves the action of `H` to the second object. Perfectness of the middle
phase recovers the degree from the eigenvalues.
-/

namespace WeylLib.Cohomology.TwistedDouble.PointedBimodule

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}

/-- Diagonal matrix of a phase depending on the degree. -/
def weight (X : Graded ω) (c : G → ℂˣ) : Matrix X.I X.I ℂ :=
  Matrix.diagonal fun i => (c (X.deg i) : ℂ)

lemma weight_mul (X Y : Graded ω) (c : G → ℂˣ) (m : Matrix X.I Y.I ℂ) (i : X.I) (j : Y.I) :
    (weight X c * m) i j = c (X.deg i) * m i j := Matrix.diagonal_mul _ _ _ _

lemma mul_weight {I : Type} [Fintype I] (Y : Graded ω) (c : G → ℂˣ) (m : Matrix I Y.I ℂ)
    (i : I) (j : Y.I) : (m * weight Y c) i j = m i j * c (Y.deg j) := Matrix.mul_diagonal _ _ _ _

lemma weight_left {I : Type} (X : Graded ω) (c : G → ℂˣ) (m : Matrix X.I I ℂ) (i : X.I) (j : I) :
    (weight X c * m) i j = c (X.deg i) * m i j := Matrix.diagonal_mul _ _ _ _

lemma weight_cancel (X : Graded ω) (c : G → ℂˣ) :
    weight X c * weight X (fun g => (c g)⁻¹) = 1 := by
  rw [weight, weight, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  rw [← Units.val_mul, mul_inv_cancel, Units.val_one]

lemma weight_cancel' (X : Graded ω) (c : G → ℂˣ) :
    weight X (fun g => (c g)⁻¹) * weight X c = 1 := mul_eq_one_comm.mp (weight_cancel X c)

lemma weight_graded {X Y : Graded ω} (f : X ⟶ Y) (c : G → ℂˣ) :
    weight X c * f.mat = f.mat * weight Y c := by
  ext i j
  rw [weight_mul, mul_weight]
  by_cases h : f.mat i j = 0
  · simp [h]
  rw [f.preserves i j h, mul_comm]

variable (B : PointedBimodule ω ω' K)

/-- The left module constraint of the action of `X`. -/
def turn (X : TwistedDouble ω) (g : G) (k : K) : Matrix X.1.I X.1.I ℂ :=
  weight X.1 (fun x => (B.L x g k)⁻¹) * act X g * weight X.1 (fun x => B.L g x k)

/-- The right module constraint of the action of `Y`. -/
def slide (Y : TwistedDouble ω') (k : K) (h : H) : Matrix Y.1.I Y.1.I ℂ :=
  weight Y.1 (fun y => B.R k y h) * act Y h * weight Y.1 (fun y => (B.R k h y)⁻¹)

lemma turn_entry (X : TwistedDouble ω) (g : G) (k : K) (i j : X.1.I) :
    B.turn X g k i j = ((B.L (X.1.deg i) g k)⁻¹ : ℂˣ) * act X g i j * B.L g (X.1.deg j) k := by
  rw [turn, mul_weight, weight_mul]

lemma slide_entry (Y : TwistedDouble ω') (k : K) (h : H) (i j : Y.1.I) :
    B.slide Y k h i j = B.R k (Y.1.deg i) h * act Y h i j * ((B.R k h (Y.1.deg j))⁻¹ : ℂˣ) := by
  rw [slide, mul_weight, weight_mul]

lemma turn_natural {X X' : TwistedDouble ω} (f : X ⟶ X') (g : G) (k : K) :
    f.f.mat * B.turn X' g k = B.turn X g k * f.f.mat := by
  rw [turn, turn, Matrix.mul_assoc _ (weight X.1 _) f.f.mat, weight_graded f.f,
    ← Matrix.mul_assoc _ f.f.mat, Matrix.mul_assoc _ (act X g), ← (commute X X' f.f).mp f.comm g,
    ← Matrix.mul_assoc (weight X.1 _) f.f.mat, weight_graded f.f]
  simp only [Matrix.mul_assoc]

lemma slide_natural {Y Y' : TwistedDouble ω'} (f : Y ⟶ Y') (k : K) (h : H) :
    f.f.mat * B.slide Y' k h = B.slide Y k h * f.f.mat := by
  rw [slide, slide, Matrix.mul_assoc _ (weight Y.1 _) f.f.mat, weight_graded f.f,
    ← Matrix.mul_assoc _ f.f.mat, Matrix.mul_assoc _ (act Y h), ← (commute Y Y' f.f).mp f.comm h,
    ← Matrix.mul_assoc (weight Y.1 _) f.f.mat, weight_graded f.f]
  simp only [Matrix.mul_assoc]

lemma turn_reflect {X X' : TwistedDouble ω} (f : X.1 ⟶ X'.1) (g : G) (k : K)
    (h : f.mat * B.turn X' g k = B.turn X g k * f.mat) : f.mat * act X' g = act X g * f.mat := by
  have a : weight X.1 (fun x => B.L x g k) * (f.mat * B.turn X' g k) *
      weight X'.1 (fun x => (B.L g x k)⁻¹) = f.mat * act X' g := by
    rw [← Matrix.mul_assoc, weight_graded f, turn]
    simp only [Matrix.mul_assoc]
    rw [weight_cancel, Matrix.mul_one, ← Matrix.mul_assoc (weight X'.1 _), weight_cancel,
      Matrix.one_mul]
  have b : weight X.1 (fun x => B.L x g k) * (B.turn X g k * f.mat) *
      weight X'.1 (fun x => (B.L g x k)⁻¹) = act X g * f.mat := by
    rw [turn]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc (weight X.1 _) (weight X.1 _), weight_cancel, Matrix.one_mul,
      ← weight_graded f, ← Matrix.mul_assoc (weight X.1 _) (weight X.1 _), weight_cancel,
      Matrix.one_mul]
  rw [← a, ← b, h]

lemma slide_reflect {Y Y' : TwistedDouble ω'} (f : Y.1 ⟶ Y'.1) (k : K) (h : H)
    (e : f.mat * B.slide Y' k h = B.slide Y k h * f.mat) : f.mat * act Y' h = act Y h * f.mat := by
  have a : weight Y.1 (fun y => (B.R k y h)⁻¹) * (f.mat * B.slide Y' k h) *
      weight Y'.1 (fun y => B.R k h y) = f.mat * act Y' h := by
    rw [← Matrix.mul_assoc, weight_graded f, slide]
    simp only [Matrix.mul_assoc]
    rw [weight_cancel', Matrix.mul_one, ← Matrix.mul_assoc (weight Y'.1 _), weight_cancel',
      Matrix.one_mul]
  have b : weight Y.1 (fun y => (B.R k y h)⁻¹) * (B.slide Y k h * f.mat) *
      weight Y'.1 (fun y => B.R k h y) = act Y h * f.mat := by
    rw [slide]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc (weight Y.1 _) (weight Y.1 _), weight_cancel', Matrix.one_mul,
      ← weight_graded f, ← Matrix.mul_assoc (weight Y.1 _) (weight Y.1 _), weight_cancel',
      Matrix.one_mul]
  rw [← a, ← b, e]

namespace Intertwiner
variable {B} {X : TwistedDouble ω} {Y : TwistedDouble ω'}

lemma turn_eq (C : B.Intertwiner X Y) (g : G) (k : K) :
    B.turn X g k * C.φ k = C.φ (B.p g * k) * weight Y.1 (B.M g k) := by
  ext i j
  rw [mul_weight, C.left, Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro r _
  rw [turn_entry, mul_inv, Units.val_mul]
  have e : ((B.M g k (Y.1.deg j))⁻¹ : ℂˣ) * (B.M g k (Y.1.deg j) : ℂ) = 1 := by
    rw [← Units.val_mul, inv_mul_cancel, Units.val_one]
  linear_combination (-((B.L (X.1.deg i) g k)⁻¹ : ℂˣ) * act X g i r *
    (B.L g (X.1.deg r) k * C.φ k r j) : ℂ) * e

lemma slide_eq (C : B.Intertwiner X Y) (k : K) (h : H) :
    C.φ k * B.slide Y k h = weight X.1 (fun x => B.M x k h) * C.φ (k * B.q h) := by
  ext i j
  rw [weight_left, C.right, Matrix.mul_apply, Finset.mul_sum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro r _
  rw [slide_entry, mul_inv, Units.val_mul]
  have e : (B.M (X.1.deg i) k h : ℂ) * ((B.M (X.1.deg i) k h)⁻¹ : ℂˣ) = 1 := by
    rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
  linear_combination (-((B.R k h (Y.1.deg j))⁻¹ : ℂˣ) * act Y h r j *
    (B.R k (Y.1.deg r) h * C.φ k i r) : ℂ) * e

end Intertwiner

namespace Correspondence
variable {B} {X X' : TwistedDouble ω} {Y Y' : TwistedDouble ω'}

lemma inv_graded (C : B.Correspondence X Y) (k : K) (j : Y.1.I) (i : X.1.I) (h : C.ψ k j i ≠ 0) :
    B.p (X.1.deg i) * k = k * B.q (Y.1.deg j) := by
  classical
  let D : Matrix X.1.I X.1.I ℂ := Matrix.diagonal fun r =>
    if B.p (X.1.deg r) * k = B.p (X.1.deg i) * k then 1 else 0
  let E : Matrix Y.1.I Y.1.I ℂ := Matrix.diagonal fun r =>
    if k * B.q (Y.1.deg r) = B.p (X.1.deg i) * k then 1 else 0
  have c : D * C.φ k = C.φ k * E := by
    ext r s
    rw [Matrix.diagonal_mul, Matrix.mul_diagonal]
    by_cases z : C.φ k r s = 0
    · simp [z]
    rw [C.graded k r s z, mul_comm]
  have d : C.ψ k * D = E * C.ψ k := by
    calc
      _ = C.ψ k * (D * C.φ k) * C.ψ k := by
        rw [Matrix.mul_assoc, Matrix.mul_assoc D, C.hom_inv, Matrix.mul_one]
      _ = _ := by rw [c, ← Matrix.mul_assoc, C.inv_hom, Matrix.one_mul]
  have e := congrFun₂ d j i
  rw [Matrix.mul_diagonal, Matrix.diagonal_mul, ite_eq_left rfl, mul_one] at e
  by_contra ne
  rw [ite_eq_right (Ne.symm ne), zero_mul] at e
  exact h e

end Correspondence

/-- The middle phase separates degrees on a fiber of `q`. -/
lemma separate_right (k : K) (y y' : H) (hq : B.q y = B.q y')
    (h : ∀ a, B.p a = 1 → B.M a k y = B.M a k y') : y = y' := by
  by_contra ne
  obtain ⟨a, ha, hm⟩ := B.perfect_right (k * B.q y) (y⁻¹ * y') (by simp [hq])
    (fun e => ne (inv_mul_eq_one.mp e))
  apply hm
  have e := B.mixed_right a k y (y⁻¹ * y')
  rw [ha, one_mul, mul_inv_cancel_left, mul_assoc, ← h a ha] at e
  simpa using mul_left_cancel e

/-- The middle phase separates degrees on a fiber of `p`. -/
lemma separate_left (k : K) (x x' : G) (hp : B.p x = B.p x')
    (h : ∀ b, B.q b = 1 → B.M x k b = B.M x' k b) : x = x' := by
  by_contra ne
  obtain ⟨b, hb, hm⟩ := B.perfect_left (B.p x * k) (x' * x⁻¹) (by simp [hp])
    (fun e => ne (mul_inv_eq_one.mp e).symm)
  apply hm
  have e := B.mixed_left (x' * x⁻¹) x k b
  rw [hb, mul_one, inv_mul_cancel_right, ← h b hb] at e
  have t := mul_right_cancel e
  exact mul_left_cancel (t.trans (mul_one _).symm)

namespace Correspondence
variable {B} {X X' : TwistedDouble ω} {Y Y' : TwistedDouble ω'}

section Forward
variable (C : B.Correspondence X Y) (D : B.Intertwiner X' Y')

lemma cancel_left (k : K) {I : Type} {m n : Matrix Y.1.I I ℂ}
    (h : C.φ k * m = C.φ k * n) : m = n := by
  rw [← Matrix.one_mul m, ← C.inv_hom k, Matrix.mul_assoc, h, ← Matrix.mul_assoc,
    C.inv_hom, Matrix.one_mul]

/-- The matrix of the second component determined by the first. -/
def forward (f : X ⟶ X') : Matrix Y.1.I Y'.1.I ℂ :=
  C.ψ 1 * f.f.mat * D.φ 1

lemma forward_mul (f : X ⟶ X') : C.φ 1 * forward C D f = f.f.mat * D.φ 1 := by
  rw [forward, Matrix.mul_assoc, ← Matrix.mul_assoc, C.hom_inv, Matrix.one_mul]

lemma forward_graded (f : X ⟶ X') (i : Y.1.I) (j : Y'.1.I)
    (h : forward C D f i j ≠ 0) : Y.1.deg i = Y'.1.deg j := by
  apply B.separate_right 1
  · obtain ⟨s, _, hs⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ s, (C.ψ 1 * f.f.mat) i s * D.φ 1 s j ≠ 0 from h)
    obtain ⟨r, _, hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ r, C.ψ 1 i r * f.f.mat r s ≠ 0 from left_ne_zero_of_mul hs)
    have a := C.inv_graded 1 i r (left_ne_zero_of_mul hr)
    have b := D.graded 1 s j (right_ne_zero_of_mul hs)
    rw [← f.f.preserves r s (right_ne_zero_of_mul hr)] at b
    simpa using a.symm.trans b
  · intro a ha
    have e : forward C D f * weight Y'.1 (B.M a 1) =
        weight Y.1 (B.M a 1) * forward C D f := by
      apply cancel_left C 1
      have s := C.turn_eq a 1
      have t := D.turn_eq a 1
      rw [ha, one_mul] at s t
      rw [← Matrix.mul_assoc, forward_mul, Matrix.mul_assoc, ← t, ← Matrix.mul_assoc,
        turn_natural, ← Matrix.mul_assoc, ← s, Matrix.mul_assoc, Matrix.mul_assoc, forward_mul]
    have u := congrFun₂ e i j
    rw [mul_weight, weight_mul, mul_comm] at u
    exact (Units.ext (mul_right_cancel₀ h u)).symm

/-- The second component determined by the first, as a graded map. -/
def forwardMap (f : X ⟶ X') : Y.1 ⟶ Y'.1 := ⟨forward C D f, forward_graded C D f⟩

lemma forward_all (f : X ⟶ X') (k : K) :
    C.φ k * forward C D f = f.f.mat * D.φ k := by
  obtain ⟨g, rfl⟩ := B.p_surjective k
  have s := C.turn_eq g 1
  have t := D.turn_eq g 1
  rw [mul_one] at s t
  have c : C.φ (B.p g) * forward C D f * weight Y'.1 (B.M g 1) =
      f.f.mat * D.φ (B.p g) * weight Y'.1 (B.M g 1) := by
    rw [Matrix.mul_assoc, show forward C D f * weight Y'.1 (B.M g 1) =
        weight Y.1 (B.M g 1) * forward C D f from
      (weight_graded (forwardMap C D f) _).symm, ← Matrix.mul_assoc, ← s, Matrix.mul_assoc,
      forward_mul, ← Matrix.mul_assoc, ← turn_natural, Matrix.mul_assoc, t, Matrix.mul_assoc]
  have d := congrArg (· * weight Y'.1 (fun y => (B.M g 1 y)⁻¹)) c
  simpa only [Matrix.mul_assoc, weight_cancel, Matrix.mul_one] using d

lemma forward_comm (f : X ⟶ X') (h : H) :
    forward C D f * act Y' h = act Y h * forward C D f := by
  apply B.slide_reflect (forwardMap C D f) 1 h
  change forward C D f * _ = _ * forward C D f
  apply cancel_left C 1
  rw [← Matrix.mul_assoc, forward_mul, Matrix.mul_assoc, D.slide_eq, ← Matrix.mul_assoc,
    ← weight_graded f.f, Matrix.mul_assoc, ← forward_all, ← Matrix.mul_assoc, ← C.slide_eq,
    Matrix.mul_assoc]

/-- The morphism between right actions determined by one between left actions. -/
def forwardHom (f : X ⟶ X') : Y ⟶ Y' :=
  ⟨forwardMap C D f, (commute _ _ _).mpr (forward_comm C D f)⟩

end Forward

end Correspondence

namespace Pair
variable {B} {P Q : Pair B}

lemma snd_eq (f : P ⟶ Q) :
    (Hom.snd f).f.mat = P.iso.ψ 1 * (Hom.fst f).f.mat * Q.iso.φ 1 := by
  rw [Matrix.mul_assoc, ← Hom.comm f 1, ← Matrix.mul_assoc, P.iso.inv_hom, Matrix.one_mul]

lemma fst_eq (f : P ⟶ Q) :
    (Hom.fst f).f.mat = P.iso.φ 1 * (Hom.snd f).f.mat * Q.iso.ψ 1 := by
  rw [Hom.comm f 1, Matrix.mul_assoc, Q.iso.hom_inv, Matrix.mul_one]

lemma mat_ext {X Y : TwistedDouble ω} {f g : X ⟶ Y} (h : f.f.mat = g.f.mat) : f = g :=
  Center.ext _ _ (Map.ext fun i j => congrFun₂ h i j)

instance : (left B).Faithful where
  map_injective {P Q f g} h := Hom.ext h (mat_ext (by
    rw [snd_eq, snd_eq, show Hom.fst f = Hom.fst g from h]))

instance : (right B).Faithful where
  map_injective {P Q f g} h := Hom.ext (mat_ext (by
    rw [fst_eq, fst_eq, show Hom.snd f = Hom.snd g from h])) h

section Transfer
variable (P Q)

lemma cancel_right (k : K) {I : Type} {m n : Matrix I Q.fst.1.I ℂ}
    (h : m * Q.iso.φ k = n * Q.iso.φ k) : m = n := by
  rw [← Matrix.mul_one m, ← Q.iso.hom_inv k, ← Matrix.mul_assoc, h, Matrix.mul_assoc,
    Q.iso.hom_inv, Matrix.mul_one]

/-- The matrix of the first component determined by the second. -/
def backward (f : P.snd ⟶ Q.snd) : Matrix P.fst.1.I Q.fst.1.I ℂ :=
  P.iso.φ 1 * f.f.mat * Q.iso.ψ 1

lemma backward_mul (f : P.snd ⟶ Q.snd) : backward P Q f * Q.iso.φ 1 = P.iso.φ 1 * f.f.mat := by
  rw [backward, Matrix.mul_assoc, Q.iso.inv_hom, Matrix.mul_one]

lemma backward_graded (f : P.snd ⟶ Q.snd) (i : P.fst.1.I) (j : Q.fst.1.I)
    (h : backward P Q f i j ≠ 0) : P.fst.1.deg i = Q.fst.1.deg j := by
  apply B.separate_left 1
  · obtain ⟨s, _, hs⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ s, (P.iso.φ 1 * f.f.mat) i s * Q.iso.ψ 1 s j ≠ 0 from h)
    obtain ⟨r, _, hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ r, P.iso.φ 1 i r * f.f.mat r s ≠ 0 from left_ne_zero_of_mul hs)
    have a := P.iso.graded 1 i r (left_ne_zero_of_mul hr)
    have b := Q.iso.inv_graded 1 s j (right_ne_zero_of_mul hs)
    rw [← f.f.preserves r s (right_ne_zero_of_mul hr)] at b
    simpa using a.trans b.symm
  · intro b hb
    have e : weight P.fst.1 (fun x => B.M x 1 b) * backward P Q f =
        backward P Q f * weight Q.fst.1 (fun x => B.M x 1 b) := by
      apply cancel_right Q 1
      have s := P.iso.slide_eq 1 b
      have t := Q.iso.slide_eq 1 b
      rw [hb, mul_one] at s t
      rw [Matrix.mul_assoc, backward_mul, ← Matrix.mul_assoc, ← s, Matrix.mul_assoc,
        ← slide_natural, ← Matrix.mul_assoc, ← backward_mul, Matrix.mul_assoc, t,
        Matrix.mul_assoc]
    have u := congrFun₂ e i j
    rw [mul_weight, weight_mul, mul_comm] at u
    exact Units.ext (mul_left_cancel₀ h u)

/-- The first component determined by the second, as a graded map. -/
def backwardMap (f : P.snd ⟶ Q.snd) : P.fst.1 ⟶ Q.fst.1 :=
  ⟨backward P Q f, backward_graded P Q f⟩

lemma backward_all (f : P.snd ⟶ Q.snd) (k : K) :
    P.iso.φ k * f.f.mat = backward P Q f * Q.iso.φ k := by
  obtain ⟨h, rfl⟩ := B.q_surjective k
  have s := P.iso.slide_eq 1 h
  have t := Q.iso.slide_eq 1 h
  rw [one_mul] at s t
  have c : weight P.fst.1 (fun x => B.M x 1 h) * (P.iso.φ (B.q h) * f.f.mat) =
      weight P.fst.1 (fun x => B.M x 1 h) * (backward P Q f * Q.iso.φ (B.q h)) := by
    rw [← Matrix.mul_assoc, ← s, Matrix.mul_assoc, ← slide_natural, ← Matrix.mul_assoc,
      ← backward_mul, Matrix.mul_assoc, t, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
      show weight P.fst.1 (fun x => B.M x 1 h) * backward P Q f =
        backward P Q f * weight Q.fst.1 (fun x => B.M x 1 h) from
      weight_graded (backwardMap P Q f) _]
  have d := congrArg (weight P.fst.1 (fun x => (B.M x 1 h)⁻¹) * ·) c
  simpa only [← Matrix.mul_assoc, weight_cancel', Matrix.one_mul] using d

lemma backward_comm (f : P.snd ⟶ Q.snd) (g : G) :
    backward P Q f * act Q.fst g = act P.fst g * backward P Q f := by
  apply B.turn_reflect (backwardMap P Q f) g 1
  change backward P Q f * _ = _ * backward P Q f
  apply cancel_right Q 1
  rw [Matrix.mul_assoc, Q.iso.turn_eq, ← Matrix.mul_assoc, ← backward_all, Matrix.mul_assoc,
    ← weight_graded f.f, ← Matrix.mul_assoc, ← P.iso.turn_eq, Matrix.mul_assoc, ← backward_mul,
    Matrix.mul_assoc]

end Transfer

instance : (left B).Full where
  map_surjective {P Q} f := ⟨⟨f, P.iso.forwardHom Q.iso.toIntertwiner f,
    P.iso.forward_all Q.iso.toIntertwiner f⟩, rfl⟩

instance : (right B).Full where
  map_surjective {P Q} f := ⟨⟨⟨backwardMap P Q f, (commute _ _ _).mpr (backward_comm P Q f)⟩, f,
    backward_all P Q f⟩, rfl⟩

end Pair
end
end WeylLib.Cohomology.TwistedDouble.PointedBimodule
