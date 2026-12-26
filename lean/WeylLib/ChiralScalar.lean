import WeylLib.DoubleSymbols

/-!
Cyclotomic reflection without division during evaluation. Each coefficient
vector uses one positive denominator. Products apply the shared monic
polynomial reducer to integers. The cast lemmas transport that arithmetic
to the same complex embedding as the other categorical certificates.
-/
namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep RibbonCheck

def rational (v : List ℤ) : Value := v.map Int.cast

structure Polynomial where
  constant : ℤ
  higher : List ℤ

def Polynomial.coeffs (p : Polynomial) := p.constant :: p.higher
def Polynomial.lower (p : Polynomial) := rational p.coeffs

theorem Polynomial.pos (p : Polynomial) : 0 < p.coeffs.length := Nat.succ_pos _

structure Entry (p : Polynomial) where
  values : List ℤ
  length : values.length = p.coeffs.length
  den : ℕ
  pos : 0 < den
  deriving DecidableEq

namespace Entry
variable {p : Polynomial}

instance : Zero (Entry p) := ⟨⟨List.replicate p.coeffs.length 0, by simp,1,by decide⟩⟩
instance : Inhabited (Entry p) := ⟨0⟩
instance : One (Entry p) := ⟨⟨1 :: List.replicate p.higher.length 0,
  by simp [Polynomial.coeffs],1,by decide⟩⟩

def scale (d : ℕ) (a : List ℤ) := a.map ((d : ℤ) * ·)

abbrev Same (a b : Entry p) := scale b.den a.values = scale a.den b.values

def plus (a b : Entry p) : Entry p :=
  if a = 0 then b else if b = 0 then a else
    ⟨RibbonCheck.add (scale b.den a.values) (scale a.den b.values),
      by simp [RibbonCheck.add,scale,a.length,b.length],_, Nat.mul_pos a.pos b.pos⟩

instance : Add (Entry p) := ⟨plus⟩
private theorem mul_length (p : Polynomial) (a b : List ℤ) (hb : b.length = p.coeffs.length) :
    (mul p.coeffs a b).length = p.coeffs.length := by
  induction a with
  | nil => simp [mul]
  | cons c t ih =>
    let d := mul p.coeffs t b
    change (RibbonCheck.add (b.map (c * ·))
      ((0 :: d.dropLast).zipWith (fun x y => x - d.getLast?.getD 0 * y) p.coeffs)).length = _
    simp only [RibbonCheck.add, List.length_zipWith, List.length_cons, List.length_dropLast,
      List.length_map, hb, d, ih, Nat.sub_add_cancel p.pos, min_self]

def times (a b : Entry p) : Entry p :=
  if a = 0 then 0 else if b = 0 then 0 else
  if a = 1 then b else if b = 1 then a else
    ⟨RibbonCheck.mul p.coeffs a.values b.values, mul_length p _ _ b.length,_, Nat.mul_pos a.pos b.pos⟩

instance : Mul (Entry p) := ⟨times⟩

def total {n : ℕ} (v : Fin n → Entry p) : Entry p :=
  match n with
  | 0 => 0
  | k+1 => v 0 + total (n := k) (fun i => v i.succ)

variable {z : ℂ}

private theorem mul_cast (p a b : List ℤ) :
    rational (mul p a b) = mul (rational p) (rational a) (rational b) := by
  induction a with
  | nil => simp [rational,mul]
  | cons c t ih =>
    have last (u : List ℤ) : ((u.getLast?.getD 0 : ℤ) : ℚ) = (rational u).getLast?.getD 0 := by
      simp only [rational,List.getLast?_map]
      cases u.getLast? <;> simp
    change rational (RibbonCheck.add (b.map (c * ·))
      ((0 :: (mul p t b).dropLast).zipWith
        (fun x y => x - (mul p t b).getLast?.getD 0 * y) p)) =
      RibbonCheck.add ((rational b).map ((c : ℚ) * ·))
      ((0 :: (mul (rational p) (rational t) (rational b)).dropLast).zipWith
        (fun x y => x - (mul (rational p) (rational t) (rational b)).getLast?.getD 0 * y)
        (rational p))
    rw [← ih]
    have add (x y : List ℤ) : rational (RibbonCheck.add x y) =
        RibbonCheck.add (rational x) (rational y) := by
      simp only [rational,RibbonCheck.add,List.map_zipWith,List.zipWith_map_left,
        List.zipWith_map_right,Int.cast_add]
    rw [add]
    congr 1
    · simp [rational,Function.comp_def]
    · have cons (x : List ℤ) : ((0 : ℚ) :: (rational x).dropLast) =
          rational (0 :: x.dropLast) := by simp [rational]
      rw [cons]
      unfold rational at *
      simp only [List.map_zipWith,List.zipWith_map_left,List.zipWith_map_right,Int.cast_sub,
        Int.cast_mul,last]

noncomputable def eval (z : ℂ) (a : Entry p) := Scalar.eval z (rational a.values) / a.den

private theorem scale_eval (d : ℕ) (a : List ℤ) :
    Scalar.eval z (rational (scale d a)) = d * Scalar.eval z (rational a) := by
  simpa [scale,rational,Function.comp_def] using Scalar.scale z (d : ℚ) (rational a)

theorem eval_same {a b : Entry p} (h : Same a b) : eval z a = eval z b := by
  unfold eval
  rw [div_eq_div_iff (by exact_mod_cast a.pos.ne') (by exact_mod_cast b.pos.ne'),
    mul_comm, mul_comm _ (b := (a.den : ℂ)), ← scale_eval, ← scale_eval,h]

@[simp] theorem eval_zero : eval z (0 : Entry p) = 0 := by
  change Scalar.eval z (rational (List.replicate p.coeffs.length 0)) / (↑(1 : ℕ) : ℂ) = _
  simp [rational,Scalar.zero]

@[simp] theorem eval_one : eval z (1 : Entry p) = 1 := by
  change Scalar.eval z (rational (1 :: List.replicate p.higher.length 0)) / (↑(1 : ℕ) : ℂ) = _
  simp [rational,Scalar.eval,Scalar.zero]

theorem eval_add (a b : Entry p) : eval z (a + b) = eval z a + eval z b := by
  change eval z (plus a b) = _
  unfold plus
  split
  · simp_all
  split
  · simp_all
  have h : rational (RibbonCheck.add (scale b.den a.values) (scale a.den b.values)) =
      RibbonCheck.add (rational (scale b.den a.values)) (rational (scale a.den b.values)) := by
    simp only [rational,RibbonCheck.add,List.map_zipWith,List.zipWith_map_left,
      List.zipWith_map_right, Int.cast_add]
  simp only [eval,h, Scalar.sum z (show (rational (scale b.den a.values)).length =
    (rational (scale a.den b.values)).length by simp [scale,rational,a.length,b.length]),
    scale_eval,Nat.cast_mul]
  rw [div_add_div _ _ (by exact_mod_cast a.pos.ne') (by exact_mod_cast b.pos.ne')]
  ring

theorem eval_mul (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (a b : Entry p) : eval z (a * b) = eval z a * eval z b := by
  change eval z (times a b) = _
  unfold times
  split
  · simp_all
  split
  · simp_all
  split
  · simp_all
  split
  · simp_all
  have hp : 0 < p.lower.length := by simpa [Polynomial.lower,rational] using p.pos
  have hb : (rational b.values).length = p.lower.length := by simp [Polynomial.lower,rational,b.length]
  simp only [eval,mul_cast,Nat.cast_mul, div_mul_div_comm]
  rw [show rational p.coeffs = p.lower by rfl, (Scalar.product z root hp _ _ hb).2]

theorem eval_total {n : ℕ} (v : Fin n → Entry p) :
    eval z (total v) = ∑ i, eval z (v i) := by
  induction n with
  | zero => simp [total]
  | succ n ih => rw [total, eval_add, Fin.sum_univ_succ, ih]

theorem eval_ite (P : Prop) [Decidable P] (a b : Entry p) :
    eval z (if P then a else b) = if P then eval z a else eval z b := by
  split <;> rfl

end Entry

end WeylLib.Chiral
