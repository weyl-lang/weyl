namespace ModularCheck

structure Twist where
  n : Nat
  prod : Array Nat
  den : Nat
  values : Array Nat

def Twist.mul (t : Twist) (x y : Nat) : Nat := t.prod[x*t.n+y]!

def Twist.phase (t : Twist) (x y z : Nat) : Nat := t.values[(x*t.n+y)*t.n+z]!

def Twist.group (t : Twist) : Bool :=
  let ids := List.range t.n
  t.n > 0 && t.den > 0 && t.prod.size == t.n^2 &&
  ids.all fun a =>
    t.mul a 0 == a && t.mul 0 a == a && (ids.any fun b => t.mul a b == 0) &&
    ids.all fun b =>
      t.mul a b < t.n && ids.all fun c =>
        t.mul a (t.mul b c) == t.mul (t.mul a b) c

def Twist.atWord (t : Twist) (xs : List Nat) : Int :=
  t.values[xs.foldl (fun i x => i*t.n+x) 0]!

def Twist.faces (t : Twist) (pre : List Nat) : List Nat → Int
  | x :: y :: xs => t.atWord (pre ++ t.mul x y :: xs) - t.faces (pre ++ [x]) (y :: xs)
  | _ => t.atWord pre

def Twist.delta (t : Twist) (xs : List Nat) : Int :=
  t.atWord xs.tail - t.faces [] xs

def words (n : Nat) : Nat → (List Nat → Bool) → Bool
  | 0, f => f []
  | d+1, f => (List.range n).all fun i => words n d fun xs => f (i :: xs)

/-- The kernel traverses the preceding cells for every literal array lookup.
Pack the raw table once, using a radix greater than all normalized entries. -/
def Twist.packed (t : Twist) : Nat :=
  t.values.toList.foldr (fun v acc => v + (t.den+1)*acc) 0

def Twist.digit (t : Twist) (i : Nat) : Nat :=
  (t.packed / ((t.den+1)^i)) % (t.den+1)

def Twist.inRange (t : Twist) (d : Nat) : Bool :=
  t.den > 0 && t.values.size == t.n^d && t.values.toList.all (· < t.den)

private theorem unpack (r : Nat) (hr : 0 < r) (xs : List Nat)
    (small : ∀ x ∈ xs, x < r) (i : Nat) :
    xs.foldr (fun v acc => v + r*acc) 0 / r^i % r = xs[i]?.getD 0 := by
  induction xs generalizing i with
  | nil => simp
  | cons x xs ih =>
    have hx := small x List.mem_cons_self
    cases i with
    | zero => simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hx]
    | succ i =>
      rw [List.foldr_cons, Nat.pow_succ', ← Nat.div_div_eq_div_mul,
          Nat.add_mul_div_left _ _ hr, Nat.div_eq_of_lt hx, Nat.zero_add,
          List.getElem?_cons_succ]
      exact ih (fun y hy => small y (List.mem_cons_of_mem x hy)) i

/-- Packed lookup agrees with the raw numerator array on every index. -/
theorem Twist.digit_eq (t : Twist) {d : Nat} (h : t.inRange d = true) (i : Nat) :
    t.digit i = t.values[i]?.getD 0 := by
  simp only [Twist.inRange, Bool.and_eq_true, List.all_eq_true] at h
  have bound := h.2
  rw [← Array.getElem?_toList]
  exact unpack (t.den+1) (Nat.succ_pos _) t.values.toList
    (fun x hx => Nat.lt_succ_of_lt (of_decide_eq_true (bound x hx))) i

def Twist.normal (t : Twist) (d : Nat) : Bool :=
  t.inRange d &&
  words t.n d fun xs =>
    !xs.contains 0 || t.digit (xs.foldl (fun i x => i*t.n+x) 0) == 0

def Twist.onFour (t : Twist) (a b c d : Nat) : Nat :=
  t.digit (((a*t.n+b)*t.n+c)*t.n+d)

/-- The alternating faces of the bar differential, separated by sign.
We specialize the two largest degrees to avoid allocating a word per face. -/
def Twist.barThree (t : Twist) (a b c d : Nat) (check : Nat → Nat → Bool) : Bool :=
  let f := fun x y z => t.digit ((x*t.n+y)*t.n+z)
  check (f b c d + f a (t.mul b c) d + f a b c) (f (t.mul a b) c d + f a b (t.mul c d))

def Twist.allFour (t : Twist) (f : Nat → Nat → Nat → Nat → Bool) : Bool :=
  let ids := List.range t.n
  ids.all fun a => ids.all fun b => ids.all fun c => ids.all fun d => f a b c d

def Twist.closed (t : Twist) (d : Nat) : Bool :=
  t.group && t.normal d && match d with
    | 3 => t.allFour fun a b c d => t.barThree a b c d fun x y => x % t.den == y % t.den
    | 4 =>
      let f := t.onFour
      t.allFour fun a b c d => (List.range t.n).all fun e =>
        (f b c d e + f a (t.mul b c) d e + f a b c (t.mul d e)) % t.den ==
        (f (t.mul a b) c d e + f a b (t.mul c d) e + f a b c d) % t.den
    | _ => words t.n (d+1) fun xs => t.delta xs % t.den == 0

def Twist.valid (t : Twist) : Bool := t.closed 3

def Twist.equivalent (a b p : Twist) (d : Nat) : Bool :=
  d > 0 && a.n == b.n && a.n == p.n && a.prod == b.prod && a.prod == p.prod &&
  p.normal (d-1) &&
  if d == 4 then
    let r := a.den * b.den
    a.inRange d && b.inRange d &&
    a.allFour fun i j k l => p.barThree i j k l fun x y =>
      (a.onFour i j k l * b.den * p.den + y * r) % (r*p.den) ==
      (b.onFour i j k l * a.den * p.den + x * r) % (r*p.den)
  else words a.n d fun xs =>
    ((a.atWord xs * b.den - b.atWord xs * a.den) * p.den -
      p.delta xs * a.den * b.den) % ((a.den : Int) * b.den * p.den) == 0

def Twist.trivializes (t : Twist) (sub : Array Nat) (den : Nat) (psi : Array Nat) : Bool :=
  let k := sub.size
  let ids := List.range k
  let f := fun a b : Nat => psi[a*k+b]!
  k > 0 && den > 0 && sub[0]! == 0 && psi.size == k*k &&
  ids.all fun a =>
    sub[a]! < t.n && ids.all fun b =>
      (a == b || sub[a]! != sub[b]!) && f a b < den &&
      ((a != 0 && b != 0) || f a b == 0) &&
      let ab := sub.idxOf (t.mul sub[a]! sub[b]!)
      ab < k && ids.all fun c =>
        let bc := sub.idxOf (t.mul sub[b]! sub[c]!)
        bc < k &&
        ((f b c + f a bc)*t.den) % (den*t.den) ==
          ((f ab c + f a b)*t.den + t.phase sub[a]! sub[b]! sub[c]!*den) % (den*t.den)

theorem words_sound {n d : Nat} {f : List Nat → Bool} (h : words n d f = true)
    (xs : List Nat) (len : xs.length = d) (small : ∀ x ∈ xs, x < n) : f xs = true := by
  induction xs generalizing d f with
  | nil => subst d; exact h
  | cons x xs ih =>
    subst d
    simp only [List.length_cons, words, List.all_eq_true, List.mem_range] at h
    exact ih (h x (small x List.mem_cons_self)) rfl
      (fun y hy => small y (List.mem_cons_of_mem x hy))

/-- The degree-three checker entails the pentagon on raw numerator entries. -/
theorem Twist.pentagon (t : Twist) (h : t.valid = true) :
    ∀ a < t.n, ∀ b < t.n, ∀ c < t.n, ∀ d < t.n,
      (t.phase b c d + t.phase a (t.mul b c) d + t.phase a b c) % t.den =
      (t.phase (t.mul a b) c d + t.phase a b (t.mul c d)) % t.den := by
  simp only [valid, closed, Bool.and_eq_true, allFour, List.all_eq_true,
    List.mem_range, barThree, beq_iff_eq] at h
  have range := (Bool.and_eq_true _ _).mp h.1.2 |>.1
  intro a ha b hb c hc d hd
  have e := h.2 a ha b hb c hc d hd
  simp only [t.digit_eq range] at e
  have lookup (i : Nat) : t.values[i]! = t.values[i]?.getD 0 := by
    rw [getElem!_def]
    cases t.values[i]? <;> rfl
  simpa only [phase, lookup] using e

end ModularCheck
