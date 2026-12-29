import WeylLib.TwistedDoubleDualityEquivalence

/-!
# Every central object on one side has a partner on the other

The kernel `A` of `p` acts on the space underlying `X` with the twisted
characters `M(·, 1, h)`. Their projectors sum to one because the middle phase
is perfect, so a basis of joint eigenvectors gives the degrees in `H`. The
action of `H` is then forced by the right module constraint, and its projective
relation is the pentagon with three elements of `H`.
-/

namespace WeylLib.Cohomology.TwistedDouble.PointedBimodule

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}
  (B : PointedBimodule ω ω' K)

/-! ## Characters of the two kernels -/

/-- The middle phase as a character of the kernel of `p`. -/
def chi (k : K) (b : H) (hb : B.q b = 1) : B.p.ker →* ℂˣ where
  toFun a := B.M a k b
  map_one' := B.one_mid k b
  map_mul' x y := by
    have e := B.mixed_left x y k b
    rw [hb, mul_one, MonoidHom.mem_ker.mp y.2, one_mul] at e
    rw [Subgroup.coe_mul, ← mul_right_cancel e, mul_comm]

/-- The middle phase as a character of the kernel of `q`. -/
def psi (k : K) (a : G) (ha : B.p a = 1) : B.q.ker →* ℂˣ where
  toFun b := B.M a k b
  map_one' := B.mid_one a k
  map_mul' x y := by
    have e := B.mixed_right a k x y
    rw [ha, one_mul, MonoidHom.mem_ker.mp x.2, mul_one, mul_assoc] at e
    rw [Subgroup.coe_mul, ← mul_left_cancel e, mul_comm]

lemma sum_character {A : Type} [Group A] [Fintype A] (f : A →* ℂˣ) (h : f ≠ 1) :
    ∑ a, (f a : ℂ) = 0 := by
  apply sum_hom_units_eq_zero ((Units.coeHom ℂ).comp f)
  intro e
  apply h
  ext a
  exact DFunLike.congr_fun e a

variable [Fintype G]
instance kerFintype : Fintype B.p.ker := Fintype.ofFinite _

lemma sum_chi (k : K) (b : H) (hb : B.q b = 1) (nb : b ≠ 1) :
    ∑ a : B.p.ker, (B.M a k b : ℂ) = 0 := by
  apply sum_character (B.chi k b hb)
  obtain ⟨a, ha, hm⟩ := B.perfect_right k b hb nb
  exact fun e => hm (DFunLike.congr_fun e ⟨a, ha⟩)

lemma card_ne : (Fintype.card B.p.ker : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero

variable [Fintype H]
instance kerFintype' : Fintype B.q.ker := Fintype.ofFinite _

omit [Fintype G] in
lemma sum_psi (k : K) (a : G) (ha : B.p a = 1) (na : a ≠ 1) :
    ∑ b : B.q.ker, (((B.M a k b)⁻¹ : ℂˣ) : ℂ) = 0 := by
  apply sum_character (B.psi k a ha)⁻¹
  obtain ⟨b, hb, hm⟩ := B.perfect_left k a ha na
  intro e
  have t := DFunLike.congr_fun e ⟨b, hb⟩
  exact hm (inv_eq_one.mp t)

/-- A perfect pairing identifies the orders of the two kernels. -/
lemma card_eq : (Fintype.card B.p.ker : ℂ) = Fintype.card B.q.ker := by
  classical
  have one : ∑ a : B.p.ker, ∑ b : B.q.ker, (((B.M a 1 b)⁻¹ : ℂˣ) : ℂ) = (Fintype.card B.q.ker : ℂ) := by
    rw [Finset.sum_eq_single_of_mem (1 : B.p.ker) (Finset.mem_univ _)]
    · simp [B.one_mid]
    · intro a _ na
      exact B.sum_psi 1 a a.2 (fun e => na (Subtype.ext e))
  have two : ∑ b : B.q.ker, ∑ a : B.p.ker, (((B.M a 1 b)⁻¹ : ℂˣ) : ℂ) = (Fintype.card B.p.ker : ℂ) := by
    rw [Finset.sum_eq_single_of_mem (1 : B.q.ker) (Finset.mem_univ _)]
    · simp [B.mid_one]
    · intro b _ nb
      apply sum_character (B.chi 1 b b.2)⁻¹
      obtain ⟨a, ha, hm⟩ := B.perfect_right 1 b b.2 (fun e => nb (Subtype.ext e))
      intro e
      exact hm (inv_eq_one.mp (DFunLike.congr_fun e ⟨a, ha⟩))
  rw [← one, ← two, Finset.sum_comm]

omit [Fintype H] in
/-- Orthogonality of the twisted characters on one fiber of `q`. -/
lemma orthogonal [DecidableEq H] (y y' : H) (h : B.q y = B.q y') :
    ∑ a : B.p.ker, (((B.M a 1 y)⁻¹ * B.M a 1 y' : ℂˣ) : ℂ) =
      if y = y' then (Fintype.card B.p.ker : ℂ) else 0 := by
  have e (a : B.p.ker) : (B.M a 1 y)⁻¹ * B.M a 1 y' = B.M a (B.q y) (y⁻¹ * y') := by
    have t := B.mixed_right a 1 y (y⁻¹ * y')
    rw [MonoidHom.mem_ker.mp a.2, one_mul, one_mul, mul_inv_cancel_left, mul_assoc] at t
    rw [← mul_left_cancel t, mul_comm, mul_inv_cancel_right]
  simp only [e]
  split_ifs with hy
  · simp [hy, B.mid_one]
  · exact B.sum_chi _ _ (by simp [h]) (fun e => hy (inv_mul_eq_one.mp e))

/-- Completeness of the twisted characters on one fiber of `q`. -/
lemma complete_fiber [DecidableEq G] [DecidableEq K] (k : K) (a : B.p.ker) :
    ∑ h : H, (if B.q h = k then (((B.M a 1 h)⁻¹ : ℂˣ) : ℂ) else 0) =
      if (a : G) = 1 then (Fintype.card B.p.ker : ℂ) else 0 := by
  obtain ⟨h₀, rfl⟩ := B.q_surjective k
  have shift : ∑ h : H, (if B.q h = B.q h₀ then (((B.M a 1 h)⁻¹ : ℂˣ) : ℂ) else 0) =
      ∑ b : B.q.ker, (((B.M a (B.q h₀) b)⁻¹ : ℂˣ) : ℂ) * ((B.M a 1 h₀)⁻¹ : ℂˣ) := by
    rw [← Finset.sum_filter]
    symm
    apply Finset.sum_bij (fun (b : B.q.ker) _ => h₀ * b)
    · intro b _
      simp [MonoidHom.mem_ker.mp b.2]
    · intro b _ c _ e
      exact Subtype.ext (mul_left_cancel e)
    · intro h hh
      refine ⟨⟨h₀⁻¹ * h, ?_⟩, Finset.mem_univ _, by simp⟩
      simpa [MonoidHom.mem_ker, inv_mul_eq_one] using (Finset.mem_filter.mp hh).2.symm
    · intro b _
      have t := B.mixed_right a 1 h₀ b
      rw [MonoidHom.mem_ker.mp a.2, one_mul, one_mul, mul_assoc] at t
      rw [← mul_left_cancel t, mul_inv, Units.val_mul]
  rw [shift, ← Finset.sum_mul]
  split_ifs with ha
  · rw [ha, B.card_eq]
    simp [B.one_mid]
  · rw [B.sum_psi _ _ a.2 ha, zero_mul]

/-! ## Composition of the left constraints -/

omit [Fintype G] [Fintype H] in
lemma turn_one (X : TwistedDouble ω) (k : K) : B.turn X 1 k = 1 := by
  ext i j
  rw [turn_entry, act_one, Matrix.one_apply]
  by_cases h : i = j
  · subst j; simp [B.one_left, B.left_one]
  · simp [h]

omit [Fintype G] [Fintype H] in
lemma turn_shifted (X : TwistedDouble ω) (g : G) (k : K) (i j : X.1.I)
    (h : B.turn X g k i j ≠ 0) : X.1.deg i * g = g * X.1.deg j := by
  rw [turn_entry] at h
  rw [shifted X g i j (right_ne_zero_of_mul (left_ne_zero_of_mul h))]
  exact move _ _

omit [Fintype G] [Fintype H] in
private lemma turn_mul_add {A : Type} [AddCommGroup A]
    (w : G → G → G → A) (L : G → G → K → A) (p : G →* K)
    (h₁ : ∀ a b c k, L b c k + L a (b * c) k + w a b c = L (a * b) c k + L a b (p c * k))
    (x a b : G) (k : K) :
    -(L x a (p b * k)) + L a (conjugate x a) (p b * k) + (-(L (conjugate x a) b k) +
      L b (conjugate x (a * b)) k) +
      (w x a b + w a b (conjugate x (a * b)) - w a (conjugate x a) b) + L a b k =
    -(L x (a * b) k) + L (a * b) (conjugate x (a * b)) k +
      L a b (p (conjugate x (a * b)) * k) := by
  have r := h₁ x a b k
  have s := h₁ a (conjugate x a) b k
  have t := h₁ a b (conjugate x (a * b)) k
  rw [move x a] at r
  rw [move (conjugate x a) b, twice] at s
  linear_combination (norm := abel) r - s + t

omit [Fintype G] [Fintype H] in
/-- The constraints of a left action compose up to the associator. -/
lemma turn_mul (X : TwistedDouble ω) (a b : G) (k : K) (i j : X.1.I) :
    (B.turn X a (B.p b * k) * B.turn X b k) i j * B.L a b k =
      B.turn X (a * b) k i j * B.L a b (B.p (X.1.deg j) * k) := by
  let x := X.1.deg i
  have e : (B.turn X a (B.p b * k) * B.turn X b k) i j =
      ((B.L x a (B.p b * k))⁻¹ * B.L a (conjugate x a) (B.p b * k) *
        (B.L (conjugate x a) b k)⁻¹ : ℂˣ) * (act X a * act X b) i j * B.L b (X.1.deg j) k := by
    rw [Matrix.mul_apply, Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro r _
    rw [turn_entry, turn_entry]
    by_cases h : act X a i r = 0
    · simp [h]
    rw [shifted X a i r h]
    simp only [Units.val_mul, x]
    ring
  rw [e, projective, turn_entry]
  by_cases h : act X (a * b) i j = 0
  · simp [h]
  rw [shifted X (a * b) i j h]
  have t := congrArg (fun u : ℂˣ => (u : ℂ)) (turn_mul_add (A := Additive ℂˣ)
    (fun a b c => .ofMul (ω.phase a b c)) (fun a b k => .ofMul (B.L a b k)) B.p
    (fun a b c k => congrArg Additive.ofMul (B.left a b c k)) x a b k)
  change (((B.L x a (B.p b * k))⁻¹ * B.L a (conjugate x a) (B.p b * k) *
    ((B.L (conjugate x a) b k)⁻¹ * B.L b (conjugate x (a * b)) k) * ω.theta x a b * B.L a b k :
      ℂˣ) : ℂ) = (((B.L x (a * b) k)⁻¹ * B.L (a * b) (conjugate x (a * b)) k *
        B.L a b (B.p (conjugate x (a * b)) * k) : ℂˣ) : ℂ) at t
  simp only [Units.val_mul] at t ⊢
  linear_combination act X (a * b) i j * t

omit [Fintype G] [Fintype H] in
/-- Translation of the base point through the middle constraint. -/
lemma turn_shift (X : TwistedDouble ω) (g : G) (k : K) (h : H) (i j : X.1.I) :
    B.turn X g (k * B.q h) i j * (B.M g k h * B.M (X.1.deg i) (B.p g * k) h) =
      B.turn X g k i j * (B.M (X.1.deg j) k h * B.M g (B.p (X.1.deg j) * k) h) := by
  by_cases z : act X g i j = 0
  · simp [turn_entry, z]
  have m : X.1.deg i * g = g * X.1.deg j := by rw [shifted X g i j z]; exact move _ _
  have a := B.mixed_left (X.1.deg i) g k h
  have b := B.mixed_left g (X.1.deg j) k h
  rw [m] at a
  have t : (B.L (X.1.deg i) g (k * B.q h))⁻¹ * B.L g (X.1.deg j) (k * B.q h) *
      (B.M g k h * B.M (X.1.deg i) (B.p g * k) h) =
      (B.L (X.1.deg i) g k)⁻¹ * B.L g (X.1.deg j) k *
        (B.M (X.1.deg j) k h * B.M g (B.p (X.1.deg j) * k) h) := by
    generalize B.M (g * X.1.deg j) k h = q at a b
    generalize B.L (X.1.deg i) g (k * B.q h) = s at a ⊢
    generalize B.L g (X.1.deg j) (k * B.q h) = s' at b ⊢
    generalize B.M g k h * B.M (X.1.deg i) (B.p g * k) h = c at a ⊢
    generalize B.M (X.1.deg j) k h * B.M g (B.p (X.1.deg j) * k) h = c' at b ⊢
    have a' : s⁻¹ * c = q * (B.L (X.1.deg i) g k)⁻¹ := by
      rw [inv_mul_eq_iff_eq_mul, ← mul_assoc, eq_mul_inv_iff_mul_eq, a, mul_comm]
    have b' : B.L g (X.1.deg j) k * c' = q * s' := by rw [mul_comm, b]
    calc
      _ = s⁻¹ * c * s' := by ac_rfl
      _ = _ := by rw [a', mul_assoc _ _ c', b']; ac_rfl
  have u := congrArg (fun u : ℂˣ => (u : ℂ)) t
  simp only [Units.val_mul] at u
  rw [turn_entry, turn_entry]
  linear_combination act X g i j * u

/-! ## Splitting into joint eigenvectors -/

/-- The projector on the vectors of degree `h` for the new grading. -/
def proj [DecidableEq K] (X : TwistedDouble ω) (h : H) : Matrix X.1.I X.1.I ℂ := fun i j =>
  if B.p (X.1.deg i) = B.q h then
    (Fintype.card B.p.ker : ℂ)⁻¹ * ∑ a : B.p.ker, ((B.M a 1 h)⁻¹ : ℂˣ) * B.turn X a 1 i j
  else 0

variable [DecidableEq K] (X : TwistedDouble ω)

omit [Fintype G] [Fintype H] [DecidableEq K] in
lemma turn_kernel (a : B.p.ker) (i j : X.1.I) (h : B.turn X a 1 i j ≠ 0) :
    B.p (X.1.deg i) = B.p (X.1.deg j) := by
  have e := congrArg B.p (B.turn_shifted X a 1 i j h)
  simpa [MonoidHom.mem_ker.mp a.2] using e

omit [Fintype H] in
lemma eigen (a : B.p.ker) (h : H) :
    B.turn X a 1 * B.proj X h = (B.M a 1 h : ℂ) • B.proj X h := by
  ext i j
  rw [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul]
  by_cases hi : B.p (X.1.deg i) = B.q h
  · have e : ∑ r, B.turn X a 1 i r * B.proj X h r j =
        (Fintype.card B.p.ker : ℂ)⁻¹ * ∑ b : B.p.ker, ((B.M b 1 h)⁻¹ : ℂˣ) *
          (B.turn X a 1 * B.turn X b 1) i j := by
      simp only [Matrix.mul_apply, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro r _
      by_cases z : B.turn X a 1 i r = 0
      · simp [z]
      rw [proj, ite_eq_left ((B.turn_kernel X a i r z).symm.trans hi), Finset.mul_sum,
        Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro b _
      ring
    rw [e, proj, ite_eq_left hi, mul_left_comm]
    congr 1
    rw [Finset.mul_sum]
    apply Fintype.sum_equiv (Equiv.mulLeft a)
    intro b
    have t := B.turn_mul X a b 1 i j
    rw [MonoidHom.mem_ker.mp b.2, one_mul] at t
    change _ = (B.M a 1 h : ℂ) * (((B.M (a * b : G) 1 h)⁻¹ : ℂˣ) * B.turn X (a * b : G) 1 i j)
    by_cases z : B.turn X (a * b : G) 1 i j = 0
    · rw [z, zero_mul] at t
      rw [(mul_eq_zero.mp t).resolve_right (Units.ne_zero _), z]
      simp
    have hj := B.turn_kernel X (a * b) i j z
    rw [← hj, hi, mul_one] at t
    have m := B.mixed_left a b 1 h
    rw [MonoidHom.mem_ker.mp b.2, one_mul, one_mul] at m
    have m' := congrArg (fun u : ℂˣ => (u : ℂ)) (show
      (B.M b 1 h)⁻¹ * B.L a b (B.q h) = B.M a 1 h * (B.M (a * b) 1 h)⁻¹ * B.L a b 1 by
        rw [inv_mul_eq_iff_eq_mul, ← mul_assoc, ← mul_assoc, mul_right_comm, m,
          mul_right_comm, mul_inv_cancel, one_mul])
    simp only [Units.val_mul] at m'
    apply mul_right_cancel₀ (Units.ne_zero (B.L a b 1))
    linear_combination ((B.M b 1 h)⁻¹ : ℂˣ) * t + B.turn X (a * b : G) 1 i j * m'
  · rw [proj, ite_eq_right hi, mul_zero]
    apply Finset.sum_eq_zero
    intro r _
    by_cases z : B.turn X a 1 i r = 0
    · rw [z, zero_mul]
    rw [proj, ite_eq_right (fun e => hi ((B.turn_kernel X a i r z).trans e)), mul_zero]

omit [Fintype H] in
lemma proj_mul [DecidableEq H] (h h' : H) :
    B.proj X h * B.proj X h' = if h = h' then B.proj X h' else 0 := by
  ext i j
  have e : (B.proj X h * B.proj X h') i j = if B.p (X.1.deg i) = B.q h then
      (Fintype.card B.p.ker : ℂ)⁻¹ * ∑ a : B.p.ker, ((B.M a 1 h)⁻¹ : ℂˣ) *
        (B.turn X a 1 * B.proj X h') i j else 0 := by
    rw [Matrix.mul_apply]
    split_ifs with hi
    · simp only [Matrix.mul_apply, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro r _
      rw [proj, ite_eq_left hi, Finset.mul_sum, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro a _
      ring
    · exact Finset.sum_eq_zero fun r _ => by rw [proj, ite_eq_right hi, zero_mul]
  rw [e]
  by_cases z : B.proj X h' i j = 0
  · have w : (if h = h' then B.proj X h' else 0) i j = 0 := by split_ifs <;> simp [z]
    rw [w]
    simp [eigen, z]
  have hi' : B.p (X.1.deg i) = B.q h' := by
    by_contra ne
    exact z (ite_eq_right ne)
  by_cases hi : B.p (X.1.deg i) = B.q h
  · rw [ite_eq_left hi]
    simp only [eigen, Matrix.smul_apply, smul_eq_mul, ← mul_assoc, ← Units.val_mul,
      ← Finset.sum_mul]
    rw [mul_assoc, B.orthogonal h h' (hi.symm.trans hi')]
    split_ifs with hh
    · rw [← mul_assoc, inv_mul_cancel₀ B.card_ne, one_mul]
    · simp
  · rw [ite_eq_right hi, ite_eq_right (fun e => hi (by rw [e]; exact hi'))]
    rfl

lemma proj_sum : ∑ h, B.proj X h = 1 := by
  classical
  ext i j
  rw [Matrix.sum_apply]
  have e : ∑ h, B.proj X h i j = (Fintype.card B.p.ker : ℂ)⁻¹ * ∑ a : B.p.ker,
      (∑ h : H, if B.q h = B.p (X.1.deg i) then (((B.M a 1 h)⁻¹ : ℂˣ) : ℂ) else 0) *
        B.turn X a 1 i j := by
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro h _
    rw [proj]
    by_cases hi : B.p (X.1.deg i) = B.q h
    · simp [hi]
    · simp [hi, Ne.symm hi]
  rw [e]
  simp only [complete_fiber]
  rw [Finset.sum_eq_single_of_mem (1 : B.p.ker) (Finset.mem_univ _)]
  · simp only [OneMemClass.coe_one, ite_true, turn_one]
    rw [← mul_assoc, inv_mul_cancel₀ B.card_ne, one_mul]
  · intro a _ na
    rw [ite_eq_right (fun e : (a : G) = 1 => na (Subtype.ext e)), zero_mul]

/-- A basis of joint eigenvectors for the kernel of `p`, with their degrees. -/
structure Frame where
  V : Graded ω'
  φ : Matrix X.1.I V.I ℂ
  ψ : Matrix V.I X.1.I ℂ
  hom_inv : φ * ψ = 1
  inv_hom : ψ * φ = 1
  graded : ∀ i j, φ i j ≠ 0 → B.p (X.1.deg i) = B.q (V.deg j)
  eigen : ∀ a : B.p.ker, B.turn X a 1 * φ = φ * weight V (B.M a 1)

lemma frame : Nonempty (B.Frame X) := by
  classical
  let U : Graded ω := ⟨X.1.I, fun _ => 1⟩
  let P (h : H) : U ⟶ U := ⟨B.proj X h, fun _ _ _ => rfl⟩
  have sp (h : H) := graded_split (P h) (Map.ext fun i j => by
    change (B.proj X h * B.proj X h) i j = _
    rw [proj_mul, ite_eq_left rfl])
  choose T u v uv vu using sp
  have uv' (h : H) : (u h).mat * (v h).mat = 1 := congrArg Map.mat (uv h)
  have vu' (h : H) : (v h).mat * (u h).mat = B.proj X h := congrArg Map.mat (vu h)
  let V : Graded ω' := ⟨Σ h : H, (T h).I, fun j => j.1⟩
  let φ : Matrix X.1.I V.I ℂ := fun i j => (v j.1).mat i j.2
  let ψ : Matrix V.I X.1.I ℂ := fun j i => (u j.1).mat j.2 i
  have absorb (h : H) : B.proj X h * (v h).mat = (v h).mat := by
    rw [← vu', Matrix.mul_assoc, uv', Matrix.mul_one]
  have absorb' (h : H) : (u h).mat * B.proj X h = (u h).mat := by
    rw [← vu', ← Matrix.mul_assoc, uv', Matrix.one_mul]
  refine ⟨V, φ, ψ, ?_, ?_, ?_, ?_⟩
  · ext i j
    rw [← B.proj_sum X, Matrix.sum_apply]
    change (∑ r : Σ h : H, (T h).I, (v r.1).mat i r.2 * (u r.1).mat r.2 j) = _
    rw [Fintype.sum_sigma]
    exact Finset.sum_congr rfl fun h _ => congrFun₂ (vu' h) i j
  · ext ⟨h, s⟩ ⟨h', t⟩
    change ((u h).mat * (v h').mat) s t = _
    rw [← absorb' h, ← absorb h', Matrix.mul_assoc, ← Matrix.mul_assoc (B.proj X h), proj_mul,
      Matrix.one_apply]
    by_cases e : h = h'
    · subst h'
      rw [ite_eq_left rfl, absorb, uv', Matrix.one_apply]
      by_cases st : s = t
      · simp [st]
      · rw [ite_eq_right st, ite_eq_right (fun e => st (by simpa using e))]
    · rw [ite_eq_right e, Matrix.zero_mul, Matrix.mul_zero,
        ite_eq_right (fun w => e (congrArg Sigma.fst w))]
      rfl
  · rintro i ⟨h, s⟩ hn
    change (v h).mat i s ≠ 0 at hn
    rw [← absorb h] at hn
    obtain ⟨r, _, hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ r, B.proj X h i r * (v h).mat r s ≠ 0 from hn)
    by_contra ne
    exact left_ne_zero_of_mul hr (ite_eq_right ne)
  · intro a
    ext i ⟨h, s⟩
    rw [mul_weight]
    change (B.turn X a 1 * (v h).mat) i s = (v h).mat i s * B.M a 1 h
    conv_lhs => rw [← absorb h, ← Matrix.mul_assoc, eigen, Matrix.smul_mul, absorb]
    exact mul_comm _ _

end
end WeylLib.Cohomology.TwistedDouble.PointedBimodule
