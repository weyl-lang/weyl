import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.RingTheory.Polynomial.Cyclotomic.Roots
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Basic.Complex.BigOperators
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# End-to-end cyclotomic positivity soundness bridge for `ModularCheck.positive`

This module formalizes the complete mathematical soundness proof for the executable
cyclotomic arithmetic and interval positivity checker in `ModularCheck.lean`:

1. **Complex evaluation (`evalVal`)**:
   `evalVal z a := ∑ k ∈ Finset.range a.length, (a[k]! : ℂ) * z ^ k`.
2. **Cyclotomic reduction soundness**: Under the explicit polynomial-root hypothesis
   `hpoly : evalVal z p = -z ^ p.length` (so `z` is a root of the monic polynomial
   `X ^ p.length + ∑_{k < p.length} p_k X^k`) and `0 < p.length`:
   - `evalVal_shift`, `evalVal_mul`, `evalVal_power`, `evalVal_star`, `im_eq_zero_of_star_eq`.
   - `cyclotomic_evalVal_eq_neg_pow`: derives `hpoly` whenever `X ^ p.length + ∑ p_k X^k`
     equals `Polynomial.cyclotomic n ℤ`.
3. **Certified real-analysis interval soundness**:
   - `pi_bounds`: `piLo / cosScale ≤ Real.pi ≤ piHi / cosScale` from Mathlib's
     `Real.pi_gt_d20` and `Real.pi_lt_d20`.
   - Alternating Taylor bounds `cosTaylorPoly 11 x ≤ Real.cos x ≤ cosTaylorPoly 10 x` for
     all `0 ≤ x`, proved by derivative monotonicity (`monotoneOn_of_deriv_nonneg`).
   - Outward-rounded integer Taylor arithmetic soundness: `cosTaylorLo_le_cos` and
     `cos_le_cosTaylorHi`.
   - Quadrant and full-circle cosine interval soundness: `cosQuad_sound` and
     `cosInterval_sound`.
   - **End-to-end theorem (`positive_sound`)**: `positive p n a = true` together with
     `0 < p.length`, `0 < n`, and `hpoly` entails
     `0 < (evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) a).re ∧ (evalVal ... a).im = 0`.
-/

namespace WeylLib.ModularPositivityBridge

abbrev Val := List ℤ

/-- Constant integer element in the reduced basis of length `p.length`,
matching `ModularCheck.scalar`. -/
def scalar (p : Val) (c : ℤ) : Val :=
  c :: List.replicate (p.length - 1) 0

/-- Componentwise addition, matching `ModularCheck.add`. -/
def add (a b : Val) : Val :=
  a.zipWith (· + ·) b

/-- Multiplication by `ζ`, reduced modulo the monic polynomial `X ^ p.length + ∑ p_k X^k`,
matching `ModularCheck.shift`. -/
def shift (p a : Val) : Val :=
  let h := a.getLast?.getD 0
  if h == 0 then 0 :: a.dropLast else (0 :: a.dropLast).zipWith (fun x y => x - h * y) p

/-- Horner multiplication matching `ModularCheck.mulFrom`. -/
def mulFrom (p b : Val) : Val → Option Val
  | [] => none
  | c :: a => match mulFrom p b a with
    | none => if c == 0 then none else some (b.map (c * ·))
    | some v => some (if c == 0 then shift p v else add (b.map (c * ·)) (shift p v))

/-- Reduced multiplication matching `ModularCheck.mul`. -/
def mul (p a b : Val) : Val :=
  (mulFrom p b a).getD (scalar p 0)

/-- Repeated multiplication matching `ModularCheck.power`. -/
def power (p x : Val) (m : ℕ) : Val :=
  Nat.repeat (mul p x) m (scalar p 1)

/-- Complex conjugation `ζ ↦ ζ^(n - 1)` matching `ModularCheck.star`. -/
def star (p : Val) (n : ℕ) (x : Val) : Val :=
  let w := power p (shift p (scalar p 1)) (n - 1)
  x.foldr (fun c v => add (scalar p c) (mul p w v)) (scalar p 0)

def cosScale : ℕ := 1000000000000000
def piLo : ℕ := 3141592653589793
def piHi : ℕ := 3141592653589794

/-- Certified lower bound (scaled by `cosScale`) on the alternating Taylor partial sum
`S₁₁(x/cosScale) ≤ cos(x/cosScale)`, matching `ModularCheck.cosTaylorLoAux`. -/
def cosTaylorLoAux (x2Lo x2Hi : ℕ) : ℕ → ℕ → ℕ → ℕ → ℤ → ℤ
  | 0, _, _, _, acc => acc
  | rem + 1, j, tLo, tHi, acc =>
    let d := cosScale * (2 * j + 1) * (2 * j + 2)
    let nextLo := (tLo * x2Lo) / d
    let nextHi := (tHi * x2Hi + d - 1) / d
    let nextAcc := if j % 2 == 0 then acc - (nextHi : ℤ) else acc + (nextLo : ℤ)
    cosTaylorLoAux x2Lo x2Hi rem (j + 1) nextLo nextHi nextAcc

/-- Certified upper bound (scaled by `cosScale`) on the alternating Taylor partial sum
`S₁₀(x/cosScale) ≥ cos(x/cosScale)`, matching `ModularCheck.cosTaylorHiAux`. -/
def cosTaylorHiAux (x2Lo x2Hi : ℕ) : ℕ → ℕ → ℕ → ℕ → ℤ → ℤ
  | 0, _, _, _, acc => acc
  | rem + 1, j, tLo, tHi, acc =>
    let d := cosScale * (2 * j + 1) * (2 * j + 2)
    let nextLo := (tLo * x2Lo) / d
    let nextHi := (tHi * x2Hi + d - 1) / d
    let nextAcc := if j % 2 == 0 then acc - (nextLo : ℤ) else acc + (nextHi : ℤ)
    cosTaylorHiAux x2Lo x2Hi rem (j + 1) nextLo nextHi nextAcc

def cosTaylorLo (x : ℕ) : ℤ :=
  let x2Lo := (x * x) / cosScale
  let x2Hi := (x * x + cosScale - 1) / cosScale
  cosTaylorLoAux x2Lo x2Hi 11 0 cosScale cosScale (cosScale : ℤ)

def cosTaylorHi (x : ℕ) : ℤ :=
  let x2Lo := (x * x) / cosScale
  let x2Hi := (x * x + cosScale - 1) / cosScale
  cosTaylorHiAux x2Lo x2Hi 10 0 cosScale cosScale (cosScale : ℤ)

/-- Certified `[lo, hi]` interval (scaled by `cosScale`) containing `cos(m * π / n)`
for `0 ≤ 2 * m ≤ n` and `n > 0`, matching `ModularCheck.cosQuad`. -/
def cosQuad (m n : ℕ) : ℤ × ℤ :=
  if m == 0 then ((cosScale : ℤ), (cosScale : ℤ))
  else if 2 * m == n then (0, 0)
  else
    let xLo := (m * piLo) / n
    let xHi := (m * piHi + n - 1) / n
    (cosTaylorLo xHi, cosTaylorHi xLo)

/-- Certified `[lo, hi]` interval (scaled by `cosScale`) containing `cos(2πk / n)` for `n > 0`,
matching `ModularCheck.cosInterval`. -/
def cosInterval (n k : ℕ) : ℤ × ℤ :=
  let r := k % n
  if 4 * r ≤ n then
    cosQuad (2 * r) n
  else if 4 * r ≤ 2 * n then
    let (lo, hi) := cosQuad (n - 2 * r) n
    (-hi, -lo)
  else if 4 * r ≤ 3 * n then
    let (lo, hi) := cosQuad (2 * r - n) n
    (-hi, -lo)
  else
    cosQuad (2 * n - 2 * r) n

/-- Certified lower bound (scaled by `cosScale`) on `Re(∑ k, a_k ζ_n^k) = ∑ k, a_k cos(2πk / n)`,
matching `ModularCheck.realLowerAux`. -/
def realLowerAux (n k : ℕ) (acc : ℤ) : Val → ℤ
  | [] => acc
  | c :: rest =>
    if c == 0 then realLowerAux n (k + 1) acc rest
    else
      let (lo, hi) := cosInterval n k
      let term := if c > 0 then c * lo else c * hi
      realLowerAux n (k + 1) (acc + term) rest

/-- Strictly positive real cyclotomic element predicate, matching `ModularCheck.positive`
verbatim. -/
def positive (p : Val) (n : ℕ) (a : Val) : Bool :=
  decide (p.length > 0) &&
    if a == scalar p (a.headD 0) then decide (a.headD 0 > 0)
    else decide (n > 0) && star p n a == a && decide (realLowerAux n 0 0 a > 0)

/-- Evaluate a coefficient vector `a : List ℤ` at `z : ℂ`:
`evalVal z a = ∑ k ∈ Finset.range a.length, (a[k]! : ℂ) * z ^ k`. -/
def evalVal (z : ℂ) (a : List ℤ) : ℂ :=
  ∑ k ∈ Finset.range a.length, (a[k]! : ℂ) * z ^ k

@[simp]
theorem evalVal_nil (z : ℂ) : evalVal z [] = 0 := by
  simp [evalVal]

theorem evalVal_cons (z : ℂ) (c : ℤ) (a : List ℤ) :
    evalVal z (c :: a) = (c : ℂ) + z * evalVal z a := by
  unfold evalVal
  rw [List.length_cons, Finset.sum_range_succ', Finset.mul_sum]
  have h0 : ((c :: a)[0]! : ℂ) * z ^ 0 = (c : ℂ) := by
    rw [getElem!_pos (c :: a) 0 (Nat.succ_pos a.length), pow_zero, mul_one]
    rfl
  rw [h0, add_comm]
  congr 1
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' : k < a.length := Finset.mem_range.mp hk
  have hget1 : (c :: a)[k + 1]! = a[k] := by
    have hlt : k + 1 < (c :: a).length := by simp [hk']
    rw [getElem!_pos (c :: a) (k + 1) hlt]
    rfl
  have hget2 : a[k]! = a[k] := getElem!_pos a k hk'
  rw [hget1, hget2, pow_succ']
  ring

theorem evalVal_append (z : ℂ) (a b : List ℤ) :
    evalVal z (a ++ b) = evalVal z a + z ^ a.length * evalVal z b := by
  induction a with
  | nil => simp [evalVal_nil]
  | cons c rest ih =>
    rw [List.cons_append, evalVal_cons, evalVal_cons, ih, List.length_cons, pow_succ']
    ring

theorem evalVal_replicate_zero (z : ℂ) (m : ℕ) :
    evalVal z (List.replicate m 0) = 0 := by
  induction m with
  | zero => simp [evalVal_nil]
  | succ m ih =>
    rw [List.replicate_succ, evalVal_cons, ih]
    simp

theorem scalar_length {p : Val} (hp : 0 < p.length) (c : ℤ) :
    (scalar p c).length = p.length := by
  unfold scalar
  simp only [List.length_cons, List.length_replicate]
  omega

theorem evalVal_scalar (p : Val) (z : ℂ) (c : ℤ) :
    evalVal z (scalar p c) = (c : ℂ) := by
  unfold scalar
  rw [evalVal_cons, evalVal_replicate_zero, mul_zero, add_zero]

theorem evalVal_map_mul (z : ℂ) (c : ℤ) (a : List ℤ) :
    evalVal z (a.map (c * ·)) = (c : ℂ) * evalVal z a := by
  induction a with
  | nil => simp [evalVal_nil]
  | cons d rest ih =>
    rw [List.map_cons, evalVal_cons, evalVal_cons, ih, Int.cast_mul]
    ring

theorem add_length {a b : Val} (h : a.length = b.length) :
    (add a b).length = a.length := by
  unfold add
  simp [h]

theorem evalVal_add (z : ℂ) {a b : Val} (h : a.length = b.length) :
    evalVal z (add a b) = evalVal z a + evalVal z b := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => simp [add, evalVal_nil]
    | cons _ _ => simp at h
  | cons c rest ih =>
    cases b with
    | nil => simp at h
    | cons d rest' =>
      have hlen : rest.length = rest'.length := by simpa using h
      change evalVal z ((c + d) :: add rest rest') = _
      rw [evalVal_cons, ih hlen, evalVal_cons, evalVal_cons, Int.cast_add]
      ring

theorem shift_spec {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    {a : Val} (ha : a.length = p.length) :
    (shift p a).length = p.length ∧ evalVal z (shift p a) = z * evalVal z a := by
  induction a using List.reverseRecOn with
  | nil =>
    simp at ha
    omega
  | append_singleton rest c =>
    simp only [List.length_append, List.length_singleton] at ha
    unfold shift
    rw [List.getLast?_concat, Option.getD_some, List.dropLast_concat]
    by_cases hc : (c == 0) = true
    · have hc0 : c = 0 := beq_iff_eq.mp hc
      subst hc0
      rw [if_pos hc]
      constructor
      · simp [ha]
      · rw [evalVal_cons, evalVal_append, evalVal_cons, evalVal_nil]
        simp
    · rw [if_neg hc]
      have hsub : ∀ x y : ℤ, x - c * y = x + (-c) * y := fun x y => by ring
      have hzip : (0 :: rest).zipWith (fun x y => x - c * y) p =
          add (0 :: rest) (p.map ((-c) * ·)) := by
        simp only [add, List.zipWith_map_right, hsub]
      rw [hzip]
      have hlen : (0 :: rest).length = (p.map ((-c) * ·)).length := by
        simp [ha]
      constructor
      · rw [add_length hlen]
        simp [ha]
      · rw [evalVal_add z hlen, evalVal_cons, evalVal_map_mul, evalVal_append,
          evalVal_cons, evalVal_nil, hpoly, ← ha, pow_succ']
        simp only [Int.cast_zero, Int.cast_neg]
        ring

/-- **Cyclotomic shift soundness**: multiplying by `ζ` modulo `p` agrees with `z * evalVal z a`
whenever `z` satisfies `evalVal z p = -z ^ p.length`. -/
theorem evalVal_shift {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    {a : Val} (ha : a.length = p.length) :
    evalVal z (shift p a) = z * evalVal z a :=
  (shift_spec hp hpoly ha).2

private theorem mulFrom_spec {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    (a : Val) {b : Val} (hb : b.length = p.length) :
    match mulFrom p b a with
    | none => evalVal z a = 0
    | some v => v.length = p.length ∧ evalVal z v = evalVal z a * evalVal z b := by
  induction a with
  | nil =>
    simp [mulFrom, evalVal_nil]
  | cons c rest ih =>
    change match (match mulFrom p b rest with
      | none => if c == 0 then none else some (b.map (c * ·))
      | some v => some (if c == 0 then shift p v else add (b.map (c * ·)) (shift p v))) with
      | none => evalVal z (c :: rest) = 0
      | some v => v.length = p.length ∧ evalVal z v = evalVal z (c :: rest) * evalVal z b
    cases hrec : mulFrom p b rest with
    | none =>
      dsimp only
      rw [hrec] at ih
      by_cases hc : (c == 0) = true
      · have hc0 : c = 0 := beq_iff_eq.mp hc
        subst hc0
        rw [if_pos hc]
        rw [evalVal_cons, ih]
        simp
      · rw [if_neg hc]
        constructor
        · simp [hb]
        · rw [evalVal_map_mul, evalVal_cons, ih]
          ring
    | some v =>
      dsimp only
      rw [hrec] at ih
      have hsh := shift_spec hp hpoly ih.1
      by_cases hc : (c == 0) = true
      · have hc0 : c = 0 := beq_iff_eq.mp hc
        subst hc0
        rw [if_pos hc]
        refine ⟨hsh.1, ?_⟩
        rw [hsh.2, ih.2, evalVal_cons]
        simp only [Int.cast_zero, zero_add]
        ring
      · rw [if_neg hc]
        have hlen : (b.map (c * ·)).length = (shift p v).length := by
          simp [hb, hsh.1]
        refine ⟨?_, ?_⟩
        · rw [add_length hlen]
          simp [hb]
        · rw [evalVal_add z hlen, evalVal_map_mul, hsh.2, ih.2, evalVal_cons]
          ring

theorem mul_spec {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    (a : Val) {b : Val} (hb : b.length = p.length) :
    (mul p a b).length = p.length ∧ evalVal z (mul p a b) = evalVal z a * evalVal z b := by
  have hm := mulFrom_spec hp hpoly a hb
  unfold mul
  cases hrec : mulFrom p b a with
  | none =>
    rw [hrec] at hm
    simp only [Option.getD_none]
    exact ⟨scalar_length hp 0, by rw [evalVal_scalar, hm]; simp⟩
  | some v =>
    rw [hrec] at hm
    simp only [Option.getD_some]
    exact hm

/-- **Cyclotomic multiplication soundness**: `evalVal z (mul p a b) = evalVal z a * evalVal z b`. -/
theorem evalVal_mul {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    (a : Val) {b : Val} (hb : b.length = p.length) :
    evalVal z (mul p a b) = evalVal z a * evalVal z b :=
  (mul_spec hp hpoly a hb).2

theorem power_spec {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length) (x : Val) (m : ℕ) :
    (power p x m).length = p.length ∧ evalVal z (power p x m) = evalVal z x ^ m := by
  induction m with
  | zero =>
    unfold power
    simp only [Nat.repeat, pow_zero]
    exact ⟨scalar_length hp 1, by rw [evalVal_scalar]; simp⟩
  | succ m ih =>
    unfold power at ih ⊢
    change (mul p x (Nat.repeat (mul p x) m (scalar p 1))).length = p.length ∧
      evalVal z (mul p x (Nat.repeat (mul p x) m (scalar p 1))) = evalVal z x ^ (m + 1)
    have hm := mul_spec hp hpoly x ih.1
    refine ⟨hm.1, ?_⟩
    rw [hm.2, ih.2, pow_succ']

theorem evalVal_power {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length) (x : Val) (m : ℕ) :
    evalVal z (power p x m) = evalVal z x ^ m :=
  (power_spec hp hpoly x m).2

private theorem pow_pred_eq_star {z : ℂ} {n : ℕ}
    (hn : 0 < n) (hpow : z ^ n = 1) (hnorm : ‖z‖ = 1) :
    z ^ (n - 1) = Star.star z := by
  have hz0 : z ≠ 0 := by
    intro hz
    rw [hz, norm_zero] at hnorm
    exact zero_ne_one hnorm
  have hmul : z * Star.star z = 1 := by
    rw [Complex.star_def, Complex.mul_conj', hnorm, Complex.ofReal_one, one_pow]
  have hpow' : z * z ^ (n - 1) = 1 := by
    rw [← pow_succ', Nat.sub_add_cancel hn, hpow]
  exact mul_left_cancel₀ hz0 (hpow'.trans hmul.symm)

private theorem foldr_star_spec {p : Val} {z : ℂ} (hp : 0 < p.length)
    (hpoly : evalVal z p = -z ^ p.length)
    {w : Val} (hw : evalVal z w = Star.star z) (a : Val) :
    (a.foldr (fun c v => add (scalar p c) (mul p w v)) (scalar p 0)).length = p.length ∧
    evalVal z (a.foldr (fun c v => add (scalar p c) (mul p w v)) (scalar p 0)) =
      Star.star (evalVal z a) := by
  induction a with
  | nil =>
    simp only [List.foldr_nil, evalVal_nil, star_zero]
    exact ⟨scalar_length hp 0, by rw [evalVal_scalar]; simp⟩
  | cons c rest ih =>
    simp only [List.foldr_cons]
    have hm := mul_spec hp hpoly w ih.1
    have hlen : (scalar p c).length = (mul p w (rest.foldr
        (fun c v => add (scalar p c) (mul p w v)) (scalar p 0))).length := by
      rw [scalar_length hp c, hm.1]
    refine ⟨?_, ?_⟩
    · rw [add_length hlen, scalar_length hp c]
    · have hc : Star.star (c : ℂ) = (c : ℂ) := by
        rw [Complex.star_def, map_intCast]
      rw [evalVal_add z hlen, evalVal_scalar, hm.2, hw, ih.2, evalVal_cons,
        star_add, star_mul, mul_comm (Star.star (evalVal z rest)) (Star.star z), hc]

/-- **Cyclotomic conjugation soundness**: under the explicit polynomial-root hypothesis
`evalVal z p = -z ^ p.length` together with `0 < n`, `z ^ n = 1`, and `‖z‖ = 1`,
the executable `star p n a` computes the true complex conjugate `Star.star (evalVal z a)`. -/
theorem evalVal_star {p : Val} {z : ℂ} {n : ℕ}
    (hp : 0 < p.length) (hpoly : evalVal z p = -z ^ p.length)
    (hn : 0 < n) (hpow : z ^ n = 1) (hnorm : ‖z‖ = 1) (a : Val) :
    evalVal z (star p n a) = Star.star (evalVal z a) := by
  unfold star
  have hw : evalVal z (power p (shift p (scalar p 1)) (n - 1)) = Star.star z := by
    rw [evalVal_power hp hpoly _ (n - 1), evalVal_shift hp hpoly (scalar_length hp 1),
      evalVal_scalar, Int.cast_one, mul_one]
    exact pow_pred_eq_star hn hpow hnorm
  exact (foldr_star_spec hp hpoly hw a).2

/-- **Real-valuedness soundness**: if `star p n a = a` under the explicit cyclotomic
hypotheses, then `evalVal z a` is genuinely real (`(evalVal z a).im = 0`). -/
theorem im_eq_zero_of_star_eq {p : Val} {z : ℂ} {n : ℕ}
    (hp : 0 < p.length) (hpoly : evalVal z p = -z ^ p.length)
    (hn : 0 < n) (hpow : z ^ n = 1) (hnorm : ‖z‖ = 1)
    {a : Val} (hstar : star p n a = a) :
    (evalVal z a).im = 0 := by
  have heq : Star.star (evalVal z a) = evalVal z a := by
    rw [← evalVal_star hp hpoly hn hpow hnorm a, hstar]
  have him : (Star.star (evalVal z a)).im = (evalVal z a).im := congrArg Complex.im heq
  rw [Complex.star_def, Complex.conj_im] at him
  linarith

/-- **Integer positivity soundness**: if `a = scalar p c` with `0 < c`, then `evalVal z a`
is strictly positive real. -/
theorem re_pos_of_integer (p : Val) (z : ℂ) {a : Val} {c : ℤ}
    (ha : a = scalar p c) (hc : 0 < c) :
    0 < (evalVal z a).re ∧ (evalVal z a).im = 0 := by
  rw [ha, evalVal_scalar, Complex.intCast_re, Complex.intCast_im]
  exact ⟨Int.cast_pos.mpr hc, rfl⟩

/-- **Outward-rounded interval accumulation soundness**: if `lo k ≤ (z ^ k).re ≤ hi k` for
every index `k < a.length` and the outward-rounded lower bound sum is strictly positive,
then `0 < (evalVal z a).re`. -/
theorem re_pos_of_interval_bounds (z : ℂ) (a : Val) (lo hi : ℕ → ℝ)
    (hbounds : ∀ k < a.length, lo k ≤ (z ^ k).re ∧ (z ^ k).re ≤ hi k)
    (hsum : 0 < ∑ k ∈ Finset.range a.length,
      if 0 ≤ a[k]! then (a[k]! : ℝ) * lo k else (a[k]! : ℝ) * hi k) :
    0 < (evalVal z a).re := by
  have hre : (evalVal z a).re =
      ∑ k ∈ Finset.range a.length, (a[k]! : ℝ) * (z ^ k).re := by
    unfold evalVal
    rw [Complex.re_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Complex.mul_re, Complex.intCast_re, Complex.intCast_im, zero_mul, sub_zero]
  rw [hre]
  refine lt_of_lt_of_le hsum (Finset.sum_le_sum fun k hk => ?_)
  rcases hbounds k (Finset.mem_range.mp hk) with ⟨hlo, hhi⟩
  by_cases hc : 0 ≤ a[k]!
  · rw [if_pos hc]
    exact mul_le_mul_of_nonneg_left hlo (by exact_mod_cast hc)
  · rw [if_neg hc]
    have hc_le : (a[k]! : ℝ) ≤ 0 := by
      have hle : a[k]! ≤ 0 := by omega
      exact_mod_cast hle
    exact mul_le_mul_of_nonpos_left hhi hc_le

/-- **Integer-scaled interval accumulation soundness** (matching `ModularCheck.realLowerAux`
with positive integer scale `scale = cosScale`): if `(lo k : ℝ) / scale ≤ (z ^ k).re ≤ (hi k : ℝ) / scale`
for every `k < a.length` and the integer outward-rounded sum is strictly positive,
then `0 < (evalVal z a).re`. -/
theorem re_pos_of_scaled_interval_bounds (z : ℂ) (a : Val) (scale : ℕ) (hscale : 0 < scale)
    (lo hi : ℕ → ℤ)
    (hbounds : ∀ k < a.length,
      (lo k : ℝ) / (scale : ℝ) ≤ (z ^ k).re ∧ (z ^ k).re ≤ (hi k : ℝ) / (scale : ℝ))
    (hsum : 0 < ∑ k ∈ Finset.range a.length,
      if 0 < a[k]! then a[k]! * lo k else a[k]! * hi k) :
    0 < (evalVal z a).re := by
  have hS : (0 : ℝ) < (scale : ℝ) := Nat.cast_pos.mpr hscale
  apply re_pos_of_interval_bounds z a (fun k => (lo k : ℝ) / scale) (fun k => (hi k : ℝ) / scale)
    hbounds
  have hcast :
      (∑ k ∈ Finset.range a.length,
        if 0 ≤ a[k]! then (a[k]! : ℝ) * ((lo k : ℝ) / (scale : ℝ))
        else (a[k]! : ℝ) * ((hi k : ℝ) / (scale : ℝ))) =
      ((∑ k ∈ Finset.range a.length,
        if 0 < a[k]! then a[k]! * lo k else a[k]! * hi k : ℤ) : ℝ) / (scale : ℝ) := by
    rw [Int.cast_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hpos : 0 < a[k]!
    · have hge : 0 ≤ a[k]! := le_of_lt hpos
      rw [if_pos hge, if_pos hpos, Int.cast_mul, mul_div_assoc]
    · by_cases hzero : a[k]! = 0
      · rw [hzero]
        simp
      · have hnotge : ¬ 0 ≤ a[k]! := by omega
        rw [if_neg hnotge, if_neg hpos, Int.cast_mul, mul_div_assoc]
  rw [hcast]
  exact div_pos (Int.cast_pos.mpr hsum) hS

section RealAnalysisSoundness

private theorem cosScale_pos : 0 < cosScale := by
  unfold cosScale
  omega

/-- Certified `π` enclosure matching `ModularCheck.piLo` / `ModularCheck.piHi`. -/
theorem pi_bounds :
    (piLo : ℝ) / (cosScale : ℝ) ≤ Real.pi ∧ Real.pi ≤ (piHi : ℝ) / (cosScale : ℝ) := by
  have hlo : (piLo : ℝ) / (cosScale : ℝ) ≤ (3.14159265358979323846 : ℝ) := by
    unfold piLo cosScale
    norm_num
  have hhi : (3.14159265358979323847 : ℝ) ≤ (piHi : ℝ) / (cosScale : ℝ) := by
    unfold piHi cosScale
    norm_num
  exact ⟨le_trans hlo Real.pi_gt_d20.le, le_trans Real.pi_lt_d20.le hhi⟩

private theorem nat_div_le_real_div {a d : ℕ} (hd : 0 < d) :
    ((a / d : ℕ) : ℝ) ≤ (a : ℝ) / (d : ℝ) := by
  rw [le_div_iff₀ (Nat.cast_pos.mpr hd)]
  have h : (a / d) * d ≤ a := Nat.div_mul_le_self a d
  exact_mod_cast h

private theorem real_div_le_nat_ceil_div {a d : ℕ} (hd : 0 < d) :
    (a : ℝ) / (d : ℝ) ≤ (((a + d - 1) / d : ℕ) : ℝ) := by
  rw [div_le_iff₀ (Nat.cast_pos.mpr hd)]
  have hmod : (a + d - 1) % d < d := Nat.mod_lt (a + d - 1) hd
  have hdm : d * ((a + d - 1) / d) + (a + d - 1) % d = a + d - 1 := Nat.div_add_mod (a + d - 1) d
  have h : a ≤ ((a + d - 1) / d) * d := by
    rw [Nat.mul_comm]
    omega
  exact_mod_cast h

/-- Degree-`2m` Taylor polynomial of `Real.cos`. -/
noncomputable def cosTaylorPoly (m : ℕ) (x : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (m + 1), (-1 : ℝ) ^ j * x ^ (2 * j) / ((2 * j).factorial : ℝ)

/-- Degree-`(2m + 1)` Taylor polynomial of `Real.sin`. -/
noncomputable def sinTaylorPoly (m : ℕ) (x : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (m + 1), (-1 : ℝ) ^ j * x ^ (2 * j + 1) / ((2 * j + 1).factorial : ℝ)

private theorem cosTaylorPoly_zero_arg (m : ℕ) : cosTaylorPoly m 0 = 1 := by
  unfold cosTaylorPoly
  rw [Finset.sum_range_succ']
  have hrest :
      (∑ j ∈ Finset.range m,
        (-1 : ℝ) ^ (j + 1) * (0 : ℝ) ^ (2 * (j + 1)) / ((2 * (j + 1)).factorial : ℝ)) = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    have hne : 2 * (j + 1) ≠ 0 := by omega
    rw [zero_pow hne, mul_zero, zero_div]
  rw [hrest, zero_add]
  simp

private theorem sinTaylorPoly_zero_arg (m : ℕ) : sinTaylorPoly m 0 = 0 := by
  unfold sinTaylorPoly
  refine Finset.sum_eq_zero fun j _ => ?_
  rw [zero_pow (Nat.succ_ne_zero _), mul_zero, zero_div]

private theorem hasDerivAt_sinTaylorPoly (m : ℕ) (x : ℝ) :
    HasDerivAt (sinTaylorPoly m) (cosTaylorPoly m x) x := by
  unfold sinTaylorPoly cosTaylorPoly
  refine HasDerivAt.fun_sum fun j _ => ?_
  have h1 : HasDerivAt (fun t : ℝ => t ^ (2 * j + 1))
      (((2 * j + 1 : ℕ) : ℝ) * x ^ (2 * j)) x := by
    simpa only [Nat.add_sub_cancel] using hasDerivAt_pow (2 * j + 1) x
  have h2 : HasDerivAt
      (fun t : ℝ => (-1 : ℝ) ^ j * t ^ (2 * j + 1) / ((2 * j + 1).factorial : ℝ))
      ((-1 : ℝ) ^ j * (((2 * j + 1 : ℕ) : ℝ) * x ^ (2 * j)) / ((2 * j + 1).factorial : ℝ)) x :=
    (h1.const_mul ((-1 : ℝ) ^ j)).div_const ((2 * j + 1).factorial : ℝ)
  have heq :
      (-1 : ℝ) ^ j * (((2 * j + 1 : ℕ) : ℝ) * x ^ (2 * j)) / ((2 * j + 1).factorial : ℝ) =
        (-1 : ℝ) ^ j * x ^ (2 * j) / ((2 * j).factorial : ℝ) := by
    rw [Nat.factorial_succ, Nat.cast_mul]
    have hne : ((2 * j + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero _)
    rw [← mul_assoc, mul_comm ((-1 : ℝ) ^ j), mul_assoc, mul_div_mul_left _ _ hne]
  rwa [heq] at h2

private theorem hasDerivAt_cosTaylorPoly_succ (m : ℕ) (x : ℝ) :
    HasDerivAt (cosTaylorPoly (m + 1)) (-sinTaylorPoly m x) x := by
  have hfun : cosTaylorPoly (m + 1) = fun t : ℝ =>
      (∑ j ∈ Finset.range (m + 1),
        (-1 : ℝ) ^ (j + 1) * t ^ (2 * (j + 1)) / ((2 * (j + 1)).factorial : ℝ)) + 1 := by
    funext t
    unfold cosTaylorPoly
    rw [Finset.sum_range_succ']
    simp
  rw [hfun]
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j ∈ Finset.range (m + 1),
        (-1 : ℝ) ^ (j + 1) * t ^ (2 * (j + 1)) / ((2 * (j + 1)).factorial : ℝ))
      (∑ j ∈ Finset.range (m + 1),
        -((-1 : ℝ) ^ j * x ^ (2 * j + 1) / ((2 * j + 1).factorial : ℝ))) x := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    have h1 : HasDerivAt (fun t : ℝ => t ^ (2 * (j + 1)))
        (((2 * (j + 1) : ℕ) : ℝ) * x ^ (2 * j + 1)) x := by
      have hsub : 2 * (j + 1) - 1 = 2 * j + 1 := by omega
      simpa only [hsub] using hasDerivAt_pow (2 * (j + 1)) x
    have h2 : HasDerivAt
        (fun t : ℝ => (-1 : ℝ) ^ (j + 1) * t ^ (2 * (j + 1)) / ((2 * (j + 1)).factorial : ℝ))
        ((-1 : ℝ) ^ (j + 1) * (((2 * (j + 1) : ℕ) : ℝ) * x ^ (2 * j + 1)) /
          ((2 * (j + 1)).factorial : ℝ)) x :=
      (h1.const_mul ((-1 : ℝ) ^ (j + 1))).div_const ((2 * (j + 1)).factorial : ℝ)
    have heq :
        (-1 : ℝ) ^ (j + 1) * (((2 * (j + 1) : ℕ) : ℝ) * x ^ (2 * j + 1)) /
          ((2 * (j + 1)).factorial : ℝ) =
        -((-1 : ℝ) ^ j * x ^ (2 * j + 1) / ((2 * j + 1).factorial : ℝ)) := by
      have hfac : (2 * (j + 1)).factorial = (2 * (j + 1)) * (2 * j + 1).factorial := by
        rw [show 2 * (j + 1) = (2 * j + 1) + 1 by omega, Nat.factorial_succ]
      rw [hfac, Nat.cast_mul]
      have hne : ((2 * (j + 1) : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      have hfac_ne : ((2 * j + 1).factorial : ℝ) ≠ 0 :=
        Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
      field_simp
      push_cast
      rw [pow_succ]
      ring
    rwa [heq] at h2
  have htot := hsum.add_const (1 : ℝ)
  simpa only [Finset.sum_neg_distrib, sinTaylorPoly] using htot

private theorem nonneg_of_hasDerivAt_nonneg {f f' : ℝ → ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t) (h0 : 0 ≤ f 0)
    (hf' : ∀ t, 0 ≤ t → 0 ≤ f' t) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ f x := by
  have hcont : ContinuousOn f (Set.Ici 0) :=
    (continuous_iff_continuousAt.mpr fun t => (hf t).continuousAt).continuousOn
  have hdiff : DifferentiableOn ℝ f (interior (Set.Ici (0 : ℝ))) := fun t _ =>
    (hf t).differentiableAt.differentiableWithinAt
  have hmono : MonotoneOn f (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0) hcont hdiff fun t ht => by
      rw [interior_Ici] at ht
      rw [(hf t).deriv]
      exact hf' t (le_of_lt ht)
  exact le_trans h0 (hmono (Set.mem_Ici.mpr le_rfl) hx hx)

private theorem cos_sin_taylor_step (k : ℕ)
    (h1 : ∀ x, 0 ≤ x → Real.cos x ≤ cosTaylorPoly (2 * k) x) :
    (∀ x, 0 ≤ x → Real.sin x ≤ sinTaylorPoly (2 * k) x) ∧
    (∀ x, 0 ≤ x → cosTaylorPoly (2 * k + 1) x ≤ Real.cos x) ∧
    (∀ x, 0 ≤ x → sinTaylorPoly (2 * k + 1) x ≤ Real.sin x) := by
  have h2 : ∀ x, 0 ≤ x → Real.sin x ≤ sinTaylorPoly (2 * k) x := by
    intro x hx
    have hnn := nonneg_of_hasDerivAt_nonneg
      (f := fun t => sinTaylorPoly (2 * k) t - Real.sin t)
      (f' := fun t => cosTaylorPoly (2 * k) t - Real.cos t)
      (fun t => (hasDerivAt_sinTaylorPoly (2 * k) t).sub (Real.hasDerivAt_sin t))
      (by rw [sinTaylorPoly_zero_arg, Real.sin_zero, sub_self])
      (fun t ht => sub_nonneg.mpr (h1 t ht))
      hx
    linarith
  have h3 : ∀ x, 0 ≤ x → cosTaylorPoly (2 * k + 1) x ≤ Real.cos x := by
    intro x hx
    have hnn := nonneg_of_hasDerivAt_nonneg
      (f := fun t => Real.cos t - cosTaylorPoly (2 * k + 1) t)
      (f' := fun t => -Real.sin t - -sinTaylorPoly (2 * k) t)
      (fun t => (Real.hasDerivAt_cos t).sub (hasDerivAt_cosTaylorPoly_succ (2 * k) t))
      (by rw [Real.cos_zero, cosTaylorPoly_zero_arg, sub_self])
      (fun t ht => by linarith [h2 t ht])
      hx
    linarith
  have h4 : ∀ x, 0 ≤ x → sinTaylorPoly (2 * k + 1) x ≤ Real.sin x := by
    intro x hx
    have hnn := nonneg_of_hasDerivAt_nonneg
      (f := fun t => Real.sin t - sinTaylorPoly (2 * k + 1) t)
      (f' := fun t => Real.cos t - cosTaylorPoly (2 * k + 1) t)
      (fun t => (Real.hasDerivAt_sin t).sub (hasDerivAt_sinTaylorPoly (2 * k + 1) t))
      (by rw [Real.sin_zero, sinTaylorPoly_zero_arg, sub_self])
      (fun t ht => sub_nonneg.mpr (h3 t ht))
      hx
    linarith
  exact ⟨h2, h3, h4⟩

private theorem cos_sin_taylor_bounds (k : ℕ) :
    (∀ x, 0 ≤ x → Real.cos x ≤ cosTaylorPoly (2 * k) x) ∧
    (∀ x, 0 ≤ x → Real.sin x ≤ sinTaylorPoly (2 * k) x) ∧
    (∀ x, 0 ≤ x → cosTaylorPoly (2 * k + 1) x ≤ Real.cos x) ∧
    (∀ x, 0 ≤ x → sinTaylorPoly (2 * k + 1) x ≤ Real.sin x) := by
  induction k with
  | zero =>
    have h1 : ∀ x, 0 ≤ x → Real.cos x ≤ cosTaylorPoly 0 x := by
      intro x _
      unfold cosTaylorPoly
      simpa using Real.cos_le_one x
    exact ⟨h1, cos_sin_taylor_step 0 h1⟩
  | succ k ih =>
    have h1 : ∀ x, 0 ≤ x → Real.cos x ≤ cosTaylorPoly (2 * (k + 1)) x := by
      intro x hx
      have hidx : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      rw [hidx]
      have hnn := nonneg_of_hasDerivAt_nonneg
        (f := fun t => cosTaylorPoly ((2 * k + 1) + 1) t - Real.cos t)
        (f' := fun t => -sinTaylorPoly (2 * k + 1) t - -Real.sin t)
        (fun t => (hasDerivAt_cosTaylorPoly_succ (2 * k + 1) t).sub (Real.hasDerivAt_cos t))
        (by rw [cosTaylorPoly_zero_arg, Real.cos_zero, sub_self])
        (fun t ht => by linarith [ih.2.2.2 t ht])
        hx
      linarith
    exact ⟨h1, cos_sin_taylor_step (k + 1) h1⟩

theorem cosTaylorPoly_11_le_cos {x : ℝ} (hx : 0 ≤ x) :
    cosTaylorPoly 11 x ≤ Real.cos x :=
  (cos_sin_taylor_bounds 5).2.2.1 x hx

theorem cos_le_cosTaylorPoly_10 {x : ℝ} (hx : 0 ≤ x) :
    Real.cos x ≤ cosTaylorPoly 10 x :=
  (cos_sin_taylor_bounds 5).1 x hx

private noncomputable def cosTerm (y : ℝ) (j : ℕ) : ℝ :=
  y ^ (2 * j) / ((2 * j).factorial : ℝ)

private theorem cosTerm_nonneg (y : ℝ) (j : ℕ) : 0 ≤ cosTerm y j := by
  unfold cosTerm
  have hpow : 0 ≤ y ^ (2 * j) := by
    rw [pow_mul]
    exact pow_nonneg (sq_nonneg y) j
  exact div_nonneg hpow (Nat.cast_nonneg _)

private theorem cosTerm_succ (y : ℝ) (j : ℕ) :
    cosTerm y (j + 1) = cosTerm y j * y ^ 2 / (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := by
  unfold cosTerm
  have hpow : y ^ (2 * (j + 1)) = y ^ (2 * j) * y ^ 2 := by
    rw [show 2 * (j + 1) = 2 * j + 2 by omega, pow_add]
  have hfac : (2 * (j + 1)).factorial = ((2 * j + 1) * (2 * j + 2)) * (2 * j).factorial := by
    rw [show 2 * (j + 1) = (2 * j + 1) + 1 by omega, Nat.factorial_succ, Nat.factorial_succ]
    ring
  rw [hpow, hfac, Nat.cast_mul, div_mul_eq_mul_div, div_div, mul_comm ((2 * j).factorial : ℝ)]

private theorem cosTaylorPoly_succ (j : ℕ) (y : ℝ) :
    cosTaylorPoly (j + 1) y =
      cosTaylorPoly j y + if j % 2 == 0 then -cosTerm y (j + 1) else cosTerm y (j + 1) := by
  unfold cosTaylorPoly cosTerm
  rw [Finset.sum_range_succ]
  congr 1
  have hmod : j % 2 = 0 ∨ j % 2 = 1 := by omega
  rcases hmod with h | h
  · have hbeq : (j % 2 == 0) = true := beq_iff_eq.mpr h
    rw [if_pos hbeq]
    obtain ⟨m, hm⟩ : ∃ m, j = 2 * m := ⟨j / 2, by omega⟩
    rw [hm, pow_succ, pow_mul]
    norm_num
    ring
  · have hbeq : (j % 2 == 0) ≠ true := by
      intro hb
      have := beq_iff_eq.mp hb
      omega
    rw [if_neg hbeq]
    obtain ⟨m, hm⟩ : ∃ m, j = 2 * m + 1 := ⟨j / 2, by omega⟩
    rw [hm, pow_succ, pow_succ, pow_mul]
    norm_num

private theorem cosTaylorStep_bounds {y : ℝ} {x2Lo x2Hi j tLo tHi : ℕ}
    (hx2Lo : (x2Lo : ℝ) / (cosScale : ℝ) ≤ y ^ 2)
    (hx2Hi : y ^ 2 ≤ (x2Hi : ℝ) / (cosScale : ℝ))
    (htLo : (tLo : ℝ) / (cosScale : ℝ) ≤ cosTerm y j)
    (htHi : cosTerm y j ≤ (tHi : ℝ) / (cosScale : ℝ)) :
    let d := cosScale * (2 * j + 1) * (2 * j + 2)
    (((tLo * x2Lo) / d : ℕ) : ℝ) / (cosScale : ℝ) ≤ cosTerm y (j + 1) ∧
    cosTerm y (j + 1) ≤ (((tHi * x2Hi + d - 1) / d : ℕ) : ℝ) / (cosScale : ℝ) := by
  intro d
  have hS : (0 : ℝ) < (cosScale : ℝ) := Nat.cast_pos.mpr cosScale_pos
  have hd_pos : 0 < d := by
    dsimp only [d]
    exact Nat.mul_pos (Nat.mul_pos cosScale_pos (Nat.succ_pos _)) (Nat.succ_pos _)
  have hden_pos : (0 : ℝ) < (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) :=
    Nat.cast_pos.mpr (Nat.mul_pos (Nat.succ_pos _) (Nat.succ_pos _))
  have hd_cast : (d : ℝ) = (cosScale : ℝ) * (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := by
    dsimp only [d]
    simp only [Nat.cast_mul, mul_assoc]
  constructor
  · calc
      (((tLo * x2Lo) / d : ℕ) : ℝ) / (cosScale : ℝ)
        ≤ (((tLo * x2Lo : ℕ) : ℝ) / (d : ℝ)) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (nat_div_le_real_div hd_pos) hS.le
      _ = ((tLo : ℝ) / (cosScale : ℝ)) * ((x2Lo : ℝ) / (cosScale : ℝ)) /
            (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := by
          rw [hd_cast, Nat.cast_mul, div_mul_eq_div_div]
          ring
      _ ≤ cosTerm y j * y ^ 2 / (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := by
          refine div_le_div_of_nonneg_right ?_ hden_pos.le
          exact mul_le_mul htLo hx2Lo (div_nonneg (Nat.cast_nonneg _) hS.le) (cosTerm_nonneg y j)
      _ = cosTerm y (j + 1) := (cosTerm_succ y j).symm
  · calc
      cosTerm y (j + 1)
        = cosTerm y j * y ^ 2 / (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := cosTerm_succ y j
      _ ≤ ((tHi : ℝ) / (cosScale : ℝ)) * ((x2Hi : ℝ) / (cosScale : ℝ)) /
            (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) := by
          refine div_le_div_of_nonneg_right ?_ hden_pos.le
          exact mul_le_mul htHi hx2Hi (sq_nonneg y) (div_nonneg (Nat.cast_nonneg _) hS.le)
      _ = (((tHi * x2Hi : ℕ) : ℝ) / (d : ℝ)) / (cosScale : ℝ) := by
          rw [hd_cast]
          have hS0 : (cosScale : ℝ) ≠ 0 := hS.ne'
          have hden0 : (((2 * j + 1) * (2 * j + 2) : ℕ) : ℝ) ≠ 0 := hden_pos.ne'
          field_simp
          push_cast
          ring
      _ ≤ (((tHi * x2Hi + d - 1) / d : ℕ) : ℝ) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (real_div_le_nat_ceil_div hd_pos) hS.le

private theorem cosTaylorLoAux_sound {y : ℝ} {x2Lo x2Hi : ℕ}
    (hx2Lo : (x2Lo : ℝ) / (cosScale : ℝ) ≤ y ^ 2)
    (hx2Hi : y ^ 2 ≤ (x2Hi : ℝ) / (cosScale : ℝ))
    (rem j tLo tHi : ℕ) (acc : ℤ)
    (htLo : (tLo : ℝ) / (cosScale : ℝ) ≤ cosTerm y j)
    (htHi : cosTerm y j ≤ (tHi : ℝ) / (cosScale : ℝ))
    (hacc : (acc : ℝ) / (cosScale : ℝ) ≤ cosTaylorPoly j y) :
    (cosTaylorLoAux x2Lo x2Hi rem j tLo tHi acc : ℝ) / (cosScale : ℝ) ≤
      cosTaylorPoly (j + rem) y := by
  induction rem generalizing j tLo tHi acc with
  | zero =>
    simpa [cosTaylorLoAux] using hacc
  | succ rem ih =>
    unfold cosTaylorLoAux
    dsimp only
    have hstep := cosTaylorStep_bounds hx2Lo hx2Hi htLo htHi
    dsimp only at hstep
    have hacc' :
        ((if j % 2 == 0 then
            acc - (((tHi * x2Hi + cosScale * (2 * j + 1) * (2 * j + 2) - 1) /
              (cosScale * (2 * j + 1) * (2 * j + 2)) : ℕ) : ℤ)
          else
            acc + (((tLo * x2Lo) / (cosScale * (2 * j + 1) * (2 * j + 2)) : ℕ) : ℤ) : ℤ) : ℝ) /
          (cosScale : ℝ) ≤ cosTaylorPoly (j + 1) y := by
      rw [cosTaylorPoly_succ]
      by_cases hmod : (j % 2 == 0) = true
      · rw [if_pos hmod, if_pos hmod, Int.cast_sub, Int.cast_natCast, sub_div]
        linarith [hacc, hstep.2]
      · rw [if_neg hmod, if_neg hmod, Int.cast_add, Int.cast_natCast, add_div]
        linarith [hacc, hstep.1]
    have hidx : j + (rem + 1) = (j + 1) + rem := by omega
    rw [hidx]
    exact ih (j + 1) _ _ _ hstep.1 hstep.2 hacc'

private theorem cosTaylorHiAux_sound {y : ℝ} {x2Lo x2Hi : ℕ}
    (hx2Lo : (x2Lo : ℝ) / (cosScale : ℝ) ≤ y ^ 2)
    (hx2Hi : y ^ 2 ≤ (x2Hi : ℝ) / (cosScale : ℝ))
    (rem j tLo tHi : ℕ) (acc : ℤ)
    (htLo : (tLo : ℝ) / (cosScale : ℝ) ≤ cosTerm y j)
    (htHi : cosTerm y j ≤ (tHi : ℝ) / (cosScale : ℝ))
    (hacc : cosTaylorPoly j y ≤ (acc : ℝ) / (cosScale : ℝ)) :
    cosTaylorPoly (j + rem) y ≤
      (cosTaylorHiAux x2Lo x2Hi rem j tLo tHi acc : ℝ) / (cosScale : ℝ) := by
  induction rem generalizing j tLo tHi acc with
  | zero =>
    simpa [cosTaylorHiAux] using hacc
  | succ rem ih =>
    unfold cosTaylorHiAux
    dsimp only
    have hstep := cosTaylorStep_bounds hx2Lo hx2Hi htLo htHi
    dsimp only at hstep
    have hacc' :
        cosTaylorPoly (j + 1) y ≤
        ((if j % 2 == 0 then
            acc - (((tLo * x2Lo) / (cosScale * (2 * j + 1) * (2 * j + 2)) : ℕ) : ℤ)
          else
            acc + (((tHi * x2Hi + cosScale * (2 * j + 1) * (2 * j + 2) - 1) /
              (cosScale * (2 * j + 1) * (2 * j + 2)) : ℕ) : ℤ) : ℤ) : ℝ) /
          (cosScale : ℝ) := by
      rw [cosTaylorPoly_succ]
      by_cases hmod : (j % 2 == 0) = true
      · rw [if_pos hmod, if_pos hmod, Int.cast_sub, Int.cast_natCast, sub_div]
        linarith [hacc, hstep.1]
      · rw [if_neg hmod, if_neg hmod, Int.cast_add, Int.cast_natCast, add_div]
        linarith [hacc, hstep.2]
    have hidx : j + (rem + 1) = (j + 1) + rem := by omega
    rw [hidx]
    exact ih (j + 1) _ _ _ hstep.1 hstep.2 hacc'

/-- Outward-rounded integer Taylor lower bound on `Real.cos (x / cosScale)`. -/
theorem cosTaylorLo_le_cos (x : ℕ) :
    (cosTaylorLo x : ℝ) / (cosScale : ℝ) ≤ Real.cos ((x : ℝ) / (cosScale : ℝ)) := by
  have hS : (0 : ℝ) < (cosScale : ℝ) := Nat.cast_pos.mpr cosScale_pos
  have hx2Lo :
      (((x * x) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) ≤ ((x : ℝ) / (cosScale : ℝ)) ^ 2 := by
    calc
      (((x * x) / cosScale : ℕ) : ℝ) / (cosScale : ℝ)
        ≤ (((x * x : ℕ) : ℝ) / (cosScale : ℝ)) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (nat_div_le_real_div cosScale_pos) hS.le
      _ = ((x : ℝ) / (cosScale : ℝ)) ^ 2 := by rw [Nat.cast_mul]; ring
  have hx2Hi :
      ((x : ℝ) / (cosScale : ℝ)) ^ 2 ≤
        (((x * x + cosScale - 1) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) := by
    calc
      ((x : ℝ) / (cosScale : ℝ)) ^ 2
        = (((x * x : ℕ) : ℝ) / (cosScale : ℝ)) / (cosScale : ℝ) := by rw [Nat.cast_mul]; ring
      _ ≤ (((x * x + cosScale - 1) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (real_div_le_nat_ceil_div cosScale_pos) hS.le
  have ht0 : (cosScale : ℝ) / (cosScale : ℝ) = cosTerm ((x : ℝ) / (cosScale : ℝ)) 0 := by
    unfold cosTerm
    rw [div_self hS.ne']
    simp
  have hacc0 :
      ((cosScale : ℤ) : ℝ) / (cosScale : ℝ) = cosTaylorPoly 0 ((x : ℝ) / (cosScale : ℝ)) := by
    unfold cosTaylorPoly
    rw [Int.cast_natCast, div_self hS.ne']
    simp
  unfold cosTaylorLo
  dsimp only
  have hpoly := cosTaylorLoAux_sound hx2Lo hx2Hi 11 0 cosScale cosScale (cosScale : ℤ)
    ht0.le ht0.ge hacc0.le
  exact le_trans hpoly (cosTaylorPoly_11_le_cos (div_nonneg (Nat.cast_nonneg x) hS.le))

/-- Outward-rounded integer Taylor upper bound on `Real.cos (x / cosScale)`. -/
theorem cos_le_cosTaylorHi (x : ℕ) :
    Real.cos ((x : ℝ) / (cosScale : ℝ)) ≤ (cosTaylorHi x : ℝ) / (cosScale : ℝ) := by
  have hS : (0 : ℝ) < (cosScale : ℝ) := Nat.cast_pos.mpr cosScale_pos
  have hx2Lo :
      (((x * x) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) ≤ ((x : ℝ) / (cosScale : ℝ)) ^ 2 := by
    calc
      (((x * x) / cosScale : ℕ) : ℝ) / (cosScale : ℝ)
        ≤ (((x * x : ℕ) : ℝ) / (cosScale : ℝ)) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (nat_div_le_real_div cosScale_pos) hS.le
      _ = ((x : ℝ) / (cosScale : ℝ)) ^ 2 := by rw [Nat.cast_mul]; ring
  have hx2Hi :
      ((x : ℝ) / (cosScale : ℝ)) ^ 2 ≤
        (((x * x + cosScale - 1) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) := by
    calc
      ((x : ℝ) / (cosScale : ℝ)) ^ 2
        = (((x * x : ℕ) : ℝ) / (cosScale : ℝ)) / (cosScale : ℝ) := by rw [Nat.cast_mul]; ring
      _ ≤ (((x * x + cosScale - 1) / cosScale : ℕ) : ℝ) / (cosScale : ℝ) :=
          div_le_div_of_nonneg_right (real_div_le_nat_ceil_div cosScale_pos) hS.le
  have ht0 : (cosScale : ℝ) / (cosScale : ℝ) = cosTerm ((x : ℝ) / (cosScale : ℝ)) 0 := by
    unfold cosTerm
    rw [div_self hS.ne']
    simp
  have hacc0 :
      cosTaylorPoly 0 ((x : ℝ) / (cosScale : ℝ)) = ((cosScale : ℤ) : ℝ) / (cosScale : ℝ) := by
    unfold cosTaylorPoly
    rw [Int.cast_natCast, div_self hS.ne']
    simp
  unfold cosTaylorHi
  dsimp only
  have hpoly := cosTaylorHiAux_sound hx2Lo hx2Hi 10 0 cosScale cosScale (cosScale : ℤ)
    ht0.le ht0.ge hacc0.le
  exact le_trans (cos_le_cosTaylorPoly_10 (div_nonneg (Nat.cast_nonneg x) hS.le)) hpoly

/-- First-quadrant cosine interval soundness: for `0 < n` and `2 * m ≤ n`,
`cosQuad m n` encloses `Real.cos (m * π / n)` scaled by `cosScale`. -/
theorem cosQuad_sound {m n : ℕ} (hn : 0 < n) (hm : 2 * m ≤ n) :
    ((cosQuad m n).1 : ℝ) / (cosScale : ℝ) ≤ Real.cos ((m : ℝ) * Real.pi / (n : ℝ)) ∧
    Real.cos ((m : ℝ) * Real.pi / (n : ℝ)) ≤ ((cosQuad m n).2 : ℝ) / (cosScale : ℝ) := by
  have hS : (0 : ℝ) < (cosScale : ℝ) := Nat.cast_pos.mpr cosScale_pos
  have hnR : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  unfold cosQuad
  by_cases hm0 : (m == 0) = true
  · have hm' : m = 0 := beq_iff_eq.mp hm0
    subst hm'
    rw [if_pos hm0]
    simp [Real.cos_zero, div_self hS.ne']
  · rw [if_neg hm0]
    by_cases hhalf : (2 * m == n) = true
    · have hhalf' : 2 * m = n := beq_iff_eq.mp hhalf
      rw [if_pos hhalf]
      have hang : (m : ℝ) * Real.pi / (n : ℝ) = Real.pi / 2 := by
        have hn2 : (n : ℝ) = (m : ℝ) * 2 := by
          have : n = m * 2 := by omega
          exact_mod_cast this
        have hmne : (m : ℝ) ≠ 0 := by
          intro h0
          have : m = 0 := Nat.cast_eq_zero.mp h0
          omega
        rw [hn2, mul_div_mul_left Real.pi 2 hmne]
      rw [hang, Real.cos_pi_div_two]
      simp
    · rw [if_neg hhalf]
      dsimp only
      set xLo : ℕ := (m * piLo) / n
      set xHi : ℕ := (m * piHi + n - 1) / n
      have hangle_nonneg : 0 ≤ (m : ℝ) * Real.pi / (n : ℝ) :=
        div_nonneg (mul_nonneg (Nat.cast_nonneg m) Real.pi_pos.le) hnR.le
      have hangle_le_pi : (m : ℝ) * Real.pi / (n : ℝ) ≤ Real.pi := by
        rw [div_le_iff₀ hnR]
        have hmn : (m : ℝ) ≤ (n : ℝ) := by exact_mod_cast (show m ≤ n by omega)
        calc
          (m : ℝ) * Real.pi ≤ (n : ℝ) * Real.pi := mul_le_mul_of_nonneg_right hmn Real.pi_pos.le
          _ = Real.pi * (n : ℝ) := mul_comm _ _
      have hxLo_le : (xLo : ℝ) / (cosScale : ℝ) ≤ (m : ℝ) * Real.pi / (n : ℝ) := by
        calc
          (xLo : ℝ) / (cosScale : ℝ)
            ≤ (((m * piLo : ℕ) : ℝ) / (n : ℝ)) / (cosScale : ℝ) :=
              div_le_div_of_nonneg_right (nat_div_le_real_div hn) hS.le
          _ = (m : ℝ) * ((piLo : ℝ) / (cosScale : ℝ)) / (n : ℝ) := by
              rw [Nat.cast_mul]; ring
          _ ≤ (m : ℝ) * Real.pi / (n : ℝ) := by
              refine div_le_div_of_nonneg_right ?_ hnR.le
              exact mul_le_mul_of_nonneg_left pi_bounds.1 (Nat.cast_nonneg m)
      have hxHi_ge : (m : ℝ) * Real.pi / (n : ℝ) ≤ (xHi : ℝ) / (cosScale : ℝ) := by
        calc
          (m : ℝ) * Real.pi / (n : ℝ)
            ≤ (m : ℝ) * ((piHi : ℝ) / (cosScale : ℝ)) / (n : ℝ) := by
              refine div_le_div_of_nonneg_right ?_ hnR.le
              exact mul_le_mul_of_nonneg_left pi_bounds.2 (Nat.cast_nonneg m)
          _ = (((m * piHi : ℕ) : ℝ) / (n : ℝ)) / (cosScale : ℝ) := by
              rw [Nat.cast_mul]; ring
          _ ≤ (xHi : ℝ) / (cosScale : ℝ) :=
              div_le_div_of_nonneg_right (real_div_le_nat_ceil_div hn) hS.le
      have hxHi_le_pi : (xHi : ℝ) / (cosScale : ℝ) ≤ Real.pi := by
        have hmul : xHi * n ≤ m * piHi + n - 1 := Nat.div_mul_le_self (m * piHi + n - 1) n
        have h2x : n * (2 * xHi) ≤ n * (piHi + 2) := by
          have h2m : 2 * (m * piHi) ≤ n * piHi := by
            calc
              2 * (m * piHi) = (2 * m) * piHi := by ring
              _ ≤ n * piHi := Nat.mul_le_mul_right piHi hm
          have h1 : 2 * (xHi * n) ≤ 2 * (m * piHi + n - 1) := Nat.mul_le_mul_left 2 hmul
          have h2 : 2 * (m * piHi + n - 1) ≤ 2 * (m * piHi) + 2 * n := by omega
          calc
            n * (2 * xHi) = 2 * (xHi * n) := by ring
            _ ≤ 2 * (m * piHi) + 2 * n := le_trans h1 h2
            _ ≤ n * piHi + 2 * n := Nat.add_le_add_right h2m (2 * n)
            _ = n * (piHi + 2) := by ring
        have hxHi_nat : 2 * xHi ≤ piHi + 2 := Nat.le_of_mul_le_mul_left h2x hn
        have hxHi_le_3S : xHi ≤ 3 * cosScale := by
          unfold piHi at hxHi_nat
          unfold cosScale
          omega
        have hxHi_le_3 : (xHi : ℝ) / (cosScale : ℝ) ≤ 3 := by
          rw [div_le_iff₀ hS]
          have hcast : (xHi : ℝ) ≤ (3 : ℝ) * (cosScale : ℝ) := by exact_mod_cast hxHi_le_3S
          exact hcast
        exact le_trans hxHi_le_3 Real.pi_gt_three.le
      have hxLo_mem : (xLo : ℝ) / (cosScale : ℝ) ∈ Set.Icc 0 Real.pi :=
        ⟨div_nonneg (Nat.cast_nonneg xLo) hS.le, le_trans hxLo_le hangle_le_pi⟩
      have hang_mem : (m : ℝ) * Real.pi / (n : ℝ) ∈ Set.Icc 0 Real.pi :=
        ⟨hangle_nonneg, hangle_le_pi⟩
      have hxHi_mem : (xHi : ℝ) / (cosScale : ℝ) ∈ Set.Icc 0 Real.pi :=
        ⟨div_nonneg (Nat.cast_nonneg xHi) hS.le, hxHi_le_pi⟩
      constructor
      · exact le_trans (cosTaylorLo_le_cos xHi)
          (Real.antitoneOn_cos hang_mem hxHi_mem hxHi_ge)
      · exact le_trans (Real.antitoneOn_cos hxLo_mem hang_mem hxLo_le)
          (cos_le_cosTaylorHi xLo)

private theorem cos_add_nat_mul_two_pi (θ : ℝ) (q : ℕ) :
    Real.cos (θ + (q : ℝ) * (2 * Real.pi)) = Real.cos θ := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [Nat.cast_succ, add_mul, one_mul, ← add_assoc, Real.cos_add_two_pi, ih]

/-- Full-circle cosine interval soundness: for all `n > 0` and `k : ℕ`,
`cosInterval n k` encloses `Real.cos (2 * π * k / n)` scaled by `cosScale`. -/
theorem cosInterval_sound {n : ℕ} (hn : 0 < n) (k : ℕ) :
    ((cosInterval n k).1 : ℝ) / (cosScale : ℝ) ≤ Real.cos (2 * Real.pi * (k : ℝ) / (n : ℝ)) ∧
    Real.cos (2 * Real.pi * (k : ℝ) / (n : ℝ)) ≤ ((cosInterval n k).2 : ℝ) / (cosScale : ℝ) := by
  have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  set r : ℕ := k % n with hr_def
  have hr_lt : r < n := Nat.mod_lt k hn
  have hcos_mod :
      Real.cos (2 * Real.pi * (k : ℝ) / (n : ℝ)) = Real.cos (2 * Real.pi * (r : ℝ) / (n : ℝ)) := by
    have hk : (k : ℝ) = (r : ℝ) + (k / n : ℕ) * (n : ℝ) := by
      have hnat : k = r + (k / n) * n := by
        have hdm := Nat.div_add_mod k n
        rw [Nat.mul_comm] at hdm
        omega
      exact_mod_cast hnat
    have hang :
        2 * Real.pi * (k : ℝ) / (n : ℝ) =
          2 * Real.pi * (r : ℝ) / (n : ℝ) + ((k / n : ℕ) : ℝ) * (2 * Real.pi) := by
      rw [hk, mul_add, add_div]
      congr 1
      calc
        2 * Real.pi * (((k / n : ℕ) : ℝ) * (n : ℝ)) / (n : ℝ)
          = (((k / n : ℕ) : ℝ) * (2 * Real.pi)) * ((n : ℝ) / (n : ℝ)) := by ring
        _ = ((k / n : ℕ) : ℝ) * (2 * Real.pi) := by rw [div_self hn0, mul_one]
    rw [hang, cos_add_nat_mul_two_pi]
  rw [hcos_mod]
  unfold cosInterval
  dsimp only
  rw [← hr_def]
  by_cases h1 : 4 * r ≤ n
  · rw [if_pos h1]
    have hang : 2 * Real.pi * (r : ℝ) / (n : ℝ) = ((2 * r : ℕ) : ℝ) * Real.pi / (n : ℝ) := by
      rw [Nat.cast_mul, Nat.cast_ofNat]
      ring
    rw [hang]
    exact cosQuad_sound hn (by omega)
  · rw [if_neg h1]
    by_cases h2 : 4 * r ≤ 2 * n
    · rw [if_pos h2]
      have hq := cosQuad_sound (m := n - 2 * r) hn (by omega)
      rcases hqp : cosQuad (n - 2 * r) n with ⟨lo, hi⟩
      rw [hqp] at hq
      dsimp only at hq ⊢
      have hcos :
          Real.cos (2 * Real.pi * (r : ℝ) / (n : ℝ)) =
            -Real.cos (((n - 2 * r : ℕ) : ℝ) * Real.pi / (n : ℝ)) := by
        have hsub : ((n - 2 * r : ℕ) : ℝ) = (n : ℝ) - 2 * (r : ℝ) := by
          rw [Nat.cast_sub (by omega), Nat.cast_mul, Nat.cast_ofNat]
        have hang : 2 * Real.pi * (r : ℝ) / (n : ℝ) =
            Real.pi - ((n - 2 * r : ℕ) : ℝ) * Real.pi / (n : ℝ) := by
          rw [hsub, sub_mul, sub_div, mul_div_cancel_left₀ Real.pi hn0]
          ring
        rw [hang, Real.cos_pi_sub]
      rw [hcos]
      simp only [Int.cast_neg, neg_div]
      exact ⟨neg_le_neg hq.2, neg_le_neg hq.1⟩
    · rw [if_neg h2]
      by_cases h3 : 4 * r ≤ 3 * n
      · rw [if_pos h3]
        have hq := cosQuad_sound (m := 2 * r - n) hn (by omega)
        rcases hqp : cosQuad (2 * r - n) n with ⟨lo, hi⟩
        rw [hqp] at hq
        dsimp only at hq ⊢
        have hcos :
            Real.cos (2 * Real.pi * (r : ℝ) / (n : ℝ)) =
              -Real.cos (((2 * r - n : ℕ) : ℝ) * Real.pi / (n : ℝ)) := by
          have hsub : ((2 * r - n : ℕ) : ℝ) = 2 * (r : ℝ) - (n : ℝ) := by
            rw [Nat.cast_sub (by omega), Nat.cast_mul, Nat.cast_ofNat]
          have hang : ((2 * r - n : ℕ) : ℝ) * Real.pi / (n : ℝ) =
              2 * Real.pi * (r : ℝ) / (n : ℝ) - Real.pi := by
            rw [hsub, sub_mul, sub_div, mul_div_cancel_left₀ Real.pi hn0]
            ring
          rw [hang, Real.cos_sub_pi, neg_neg]
        rw [hcos]
        simp only [Int.cast_neg, neg_div]
        exact ⟨neg_le_neg hq.2, neg_le_neg hq.1⟩
      · rw [if_neg h3]
        have hq := cosQuad_sound (m := 2 * n - 2 * r) hn (by omega)
        have hcos :
            Real.cos (2 * Real.pi * (r : ℝ) / (n : ℝ)) =
              Real.cos (((2 * n - 2 * r : ℕ) : ℝ) * Real.pi / (n : ℝ)) := by
          have hsub : ((2 * n - 2 * r : ℕ) : ℝ) = 2 * (n : ℝ) - 2 * (r : ℝ) := by
            rw [Nat.cast_sub (by omega), Nat.cast_mul, Nat.cast_mul, Nat.cast_ofNat]
          have hang : 2 * Real.pi * (r : ℝ) / (n : ℝ) =
              2 * Real.pi - ((2 * n - 2 * r : ℕ) : ℝ) * Real.pi / (n : ℝ) := by
            rw [hsub, sub_mul, sub_div]
            have h2n : 2 * (n : ℝ) * Real.pi / (n : ℝ) = 2 * Real.pi := by
              calc
                2 * (n : ℝ) * Real.pi / (n : ℝ) = (2 * Real.pi) * ((n : ℝ) / (n : ℝ)) := by ring
                _ = 2 * Real.pi := by rw [div_self hn0, mul_one]
            rw [h2n]
            ring
          rw [hang, Real.cos_two_pi_sub]
        rw [hcos]
        exact hq

private theorem realLowerAux_eq_sum (n k : ℕ) (acc : ℤ) (a : Val) :
    realLowerAux n k acc a =
      acc + ∑ i ∈ Finset.range a.length,
        if 0 < a[i]! then a[i]! * (cosInterval n (k + i)).1
        else a[i]! * (cosInterval n (k + i)).2 := by
  induction a generalizing k acc with
  | nil => simp [realLowerAux]
  | cons c rest ih =>
    rw [List.length_cons, Finset.sum_range_succ']
    have h0 : (c :: rest)[0]! = c := by
      rw [getElem!_pos (c :: rest) 0 (Nat.succ_pos rest.length)]
      rfl
    have hrest : ∀ i ∈ Finset.range rest.length, (c :: rest)[i + 1]! = rest[i]! := by
      intro i hi
      have hi' : i < rest.length := Finset.mem_range.mp hi
      rw [getElem!_pos (c :: rest) (i + 1) (by simp [hi']), getElem!_pos rest i hi']
      rfl
    have hsum :
        (∑ i ∈ Finset.range rest.length,
          if 0 < (c :: rest)[i + 1]! then (c :: rest)[i + 1]! * (cosInterval n (k + (i + 1))).1
          else (c :: rest)[i + 1]! * (cosInterval n (k + (i + 1))).2) =
        ∑ i ∈ Finset.range rest.length,
          if 0 < rest[i]! then rest[i]! * (cosInterval n ((k + 1) + i)).1
          else rest[i]! * (cosInterval n ((k + 1) + i)).2 := by
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [hrest i hi, show k + (i + 1) = (k + 1) + i by omega]
    rw [hsum, h0, Nat.add_zero]
    unfold realLowerAux
    by_cases hc0 : (c == 0) = true
    · have hc : c = 0 := beq_iff_eq.mp hc0
      subst hc
      rw [if_pos hc0, ih (k + 1) acc]
      simp
    · rw [if_neg hc0]
      rcases hci : cosInterval n k with ⟨lo, hi⟩
      dsimp only
      rw [ih (k + 1)]
      by_cases hcp : 0 < c
      · have hgt : c > 0 := hcp
        rw [if_pos hgt]
        ring
      · have hngt : ¬ c > 0 := hcp
        rw [if_neg hngt]
        ring

private theorem exp_root_pow_eq_one {n : ℕ} (hn : 0 < n) :
    (Complex.exp (2 * Real.pi * Complex.I / n)) ^ n = 1 :=
  (Complex.isPrimitiveRoot_exp n (Nat.ne_of_gt hn)).pow_eq_one

private theorem exp_root_norm (n : ℕ) :
    ‖Complex.exp (2 * Real.pi * Complex.I / n)‖ = 1 := by
  have h : (2 * Real.pi * Complex.I / n : ℂ) = ((2 * Real.pi / (n : ℝ) : ℝ) : ℂ) * Complex.I := by
    simp only [Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_ofNat, Complex.ofReal_natCast]
    ring
  rw [h]
  exact Complex.norm_exp_ofReal_mul_I (2 * Real.pi / (n : ℝ))

private theorem exp_root_pow_re (n k : ℕ) :
    ((Complex.exp (2 * Real.pi * Complex.I / n)) ^ k).re =
      Real.cos (2 * Real.pi * (k : ℝ) / (n : ℝ)) := by
  rw [← Complex.exp_nat_mul]
  have h : ((k : ℕ) : ℂ) * (2 * Real.pi * Complex.I / n) =
      ((2 * Real.pi * (k : ℝ) / (n : ℝ) : ℝ) : ℂ) * Complex.I := by
    simp only [Complex.ofReal_div, Complex.ofReal_mul, Complex.ofReal_ofNat, Complex.ofReal_natCast]
    ring
  rw [h]
  exact Complex.exp_ofReal_mul_I_re (2 * Real.pi * (k : ℝ) / (n : ℝ))

/-- **End-to-end cyclotomic positivity soundness theorem**:
if `0 < p.length`, `0 < n`, `ζₙ = exp(2πi/n)` is a root of the monic reducing polynomial
`X ^ p.length + ∑ p_k X^k` (`hpoly`), and the executable checker `positive p n a` returns `true`,
then `evalVal (exp(2πi/n)) a` is genuinely real and strictly positive. -/
theorem positive_sound {p : Val} {n : ℕ} {a : Val}
    (hp : 0 < p.length) (hn : 0 < n)
    (hpoly : evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) p =
      -(Complex.exp (2 * Real.pi * Complex.I / n)) ^ p.length)
    (hpos : positive p n a = true) :
    0 < (evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) a).re ∧
    (evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) a).im = 0 := by
  unfold positive at hpos
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hpos
  rcases hpos with ⟨_, hbranch⟩
  by_cases hsc : (a == scalar p (a.headD 0)) = true
  · rw [if_pos hsc] at hbranch
    have hgt : 0 < a.headD 0 := decide_eq_true_eq.mp hbranch
    exact re_pos_of_integer p _ (beq_iff_eq.mp hsc) hgt
  · rw [if_neg hsc] at hbranch
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hbranch
    rcases hbranch with ⟨⟨_, hstar⟩, hlow⟩
    have him : (evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) a).im = 0 :=
      im_eq_zero_of_star_eq hp hpoly hn (exp_root_pow_eq_one hn) (exp_root_norm n) hstar
    have hsum : 0 < ∑ k ∈ Finset.range a.length,
        if 0 < a[k]! then a[k]! * (cosInterval n k).1
        else a[k]! * (cosInterval n k).2 := by
      have heq := realLowerAux_eq_sum n 0 0 a
      simp only [zero_add] at heq
      omega
    have hre : 0 < (evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) a).re := by
      refine re_pos_of_scaled_interval_bounds _ a cosScale cosScale_pos
        (fun k => (cosInterval n k).1) (fun k => (cosInterval n k).2) ?_ hsum
      intro k _
      rw [exp_root_pow_re]
      exact cosInterval_sound hn k
    exact ⟨hre, him⟩

/-- Helper discharging the polynomial-root hypothesis `hpoly` whenever the monic polynomial
`X ^ p.length + ∑_{k < p.length} p_k X^k` equals Mathlib's `Polynomial.cyclotomic n ℤ`. -/
theorem cyclotomic_evalVal_eq_neg_pow {p : Val} {n : ℕ} (hn : 0 < n)
    (hcyc : Polynomial.X ^ p.length +
        ∑ k ∈ Finset.range p.length, Polynomial.C (p[k]!) * Polynomial.X ^ k =
      Polynomial.cyclotomic n ℤ) :
    evalVal (Complex.exp (2 * Real.pi * Complex.I / n)) p =
      -(Complex.exp (2 * Real.pi * Complex.I / n)) ^ p.length := by
  set z : ℂ := Complex.exp (2 * Real.pi * Complex.I / n)
  have hprim : IsPrimitiveRoot z n := Complex.isPrimitiveRoot_exp n (Nat.ne_of_gt hn)
  have hroot : (Polynomial.cyclotomic n ℂ).IsRoot z := hprim.isRoot_cyclotomic hn
  have heval : (Polynomial.cyclotomic n ℤ).eval₂ (Int.castRingHom ℂ) z = 0 := by
    rw [Polynomial.eval₂_eq_eval_map, Polynomial.map_cyclotomic_int]
    exact hroot
  rw [← hcyc, Polynomial.eval₂_add, Polynomial.eval₂_pow, Polynomial.eval₂_X,
    Polynomial.eval₂_finsetSum] at heval
  have hsum :
      (∑ k ∈ Finset.range p.length,
          (Polynomial.C (p[k]!) * Polynomial.X ^ k).eval₂ (Int.castRingHom ℂ) z) =
        evalVal z p := by
    unfold evalVal
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval₂_mul, Polynomial.eval₂_C, Polynomial.eval₂_pow, Polynomial.eval₂_X]
    rfl
  rw [hsum] at heval
  exact eq_neg_of_add_eq_zero_right heval

end RealAnalysisSoundness

end WeylLib.ModularPositivityBridge
