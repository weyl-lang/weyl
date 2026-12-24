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

def Twist.normal (t : Twist) (d : Nat) : Bool :=
  t.den > 0 && t.values.size == t.n^d && words t.n d fun xs =>
    let v := t.atWord xs
    v < t.den && (!xs.contains 0 || v == 0)

def Twist.closed (t : Twist) (d : Nat) : Bool :=
  t.group && t.normal d && words t.n (d+1) fun xs => t.delta xs % t.den == 0

def Twist.valid (t : Twist) : Bool := t.closed 3

def Twist.equivalent (a b p : Twist) (d : Nat) : Bool :=
  d > 0 && a.n == b.n && a.n == p.n && a.prod == b.prod && a.prod == p.prod &&
  p.normal (d-1) && words a.n d fun xs =>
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

end ModularCheck
