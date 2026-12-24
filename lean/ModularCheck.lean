import Std

namespace ModularCheck

abbrev Val := List Int
def scalar (p : Val) (n : Int) : Val := n :: List.replicate (p.length - 1) 0
def scale (n : Nat) (x : Val) := x.map (fun a => (n : Int) * a)
def add (a b : Val) := a.zipWith (· + ·) b
def shift (p a : Val) : Val :=
  let h := a.getLast?.getD 0
  (0 :: a.dropLast).zipWith (fun x y => x - h * y) p
def mul (p a b : Val) : Val :=
  a.foldr (fun c v => add (b.map (c * ·)) (shift p v)) (scalar p 0)
def power (p x : Val) (n : Nat) : Val :=
  Nat.repeat (mul p x) n (scalar p 1)
def star (p : Val) (n : Nat) (x : Val) : Val :=
  let z := power p (shift p (scalar p 1)) (n-1)
  x.foldr (fun c v => add (scalar p c) (mul p z v)) (scalar p 0)

structure Data where
  p : Val
  n : Nat
  order : Nat
  d : Array Nat
  s : Array (Array Val)
  t : Array Val
  dual : Array Nat
  fusion : Array (Array (Array Nat))

def sum (p : Val) (indices : List Nat) (f : Nat → Val) : Val :=
  indices.foldl (fun a i => add a (f i)) (scalar p 0)

def Data.valid (a : Data) : Bool :=
  let m := a.d.size
  let p := a.p
  let ids := List.range m
  m > 0 && p.length > 0 && a.n > 0 && a.order > 0 &&
  a.s.size == m && a.t.size == m && a.dual.size == m && a.fusion.size == m &&
  a.t[0]! == scalar p 1 && a.dual[0]! == 0 && a.d[0]! == 1 &&
  (a.d.toList.map (fun x => x*x)).sum == a.order * a.order &&
  ids.all fun i =>
    a.d[i]! > 0 && a.dual[i]! < m && a.s[i]!.size == m && a.t[i]!.length == p.length &&
    a.fusion[i]!.size == m && ids.all fun j =>
      a.fusion[i]![j]!.size == m && a.s[i]![j]!.length == p.length

def Data.row (a : Data) (i : Nat) : Bool :=
  let p := a.p
  let ids := List.range a.d.size
  let s := fun j k : Nat => a.s[j]![k]!
  let t := fun j : Nat => a.t[j]!
  let r := a.dual[i]!
  a.dual[r]! == i && t r == t i && a.d[r]! == a.d[i]! &&
  s 0 i == scalar p a.d[i]! && power p (t i) a.n == scalar p 1 &&
  ids.all fun j =>
    let n := a.fusion[i]![j]!
    let support := ids.filter fun k => n[k]! != 0
    s i j == s j i && s r j == star p a.n (s i j) &&
    sum p ids (fun k => mul p (s i k) (s k j)) ==
      scalar p (if j == r then a.order * a.order else 0) &&
    mul p (mul p (t i) (t j)) (sum p ids (fun k => mul p (mul p (s i k) (t k)) (s k j))) ==
      scale a.order (s i j) &&
    (i != 0 || support == [j] && n[j]! == 1) &&
    (support.map fun k => n[k]! * a.d[k]!).sum == a.d[i]! * a.d[j]! &&
    ids.all fun l =>
      scale a.d[l]! (sum p support (fun k => scale n[k]! (s k l))) == mul p (s i l) (s j l)

def Data.boundary (a : Data) (v : Array Nat) : Bool :=
  let ids := List.range a.d.size
  v.size == a.d.size && v[0]! == 1 &&
  (ids.map fun i => v[i]! * a.d[i]!).sum == a.order &&
  ids.all fun i =>
    (v[i]! == 0 || a.t[i]! == scalar a.p 1) &&
    sum a.p ids (fun j => scale v[j]! a.s[i]![j]!) == scalar a.p (a.order * v[i]!)

structure DoubleTable where
  prod : Array Nat
  inv : Array Nat
  chars : Array (Array Val)

namespace DoubleTable

def op (g : DoubleTable) (x y : Nat) := g.prod[x*g.inv.size+y]!

def conjugate (g : DoubleTable) (x a : Nat) := g.op (g.op g.inv[x]! a) x

def pairs (g : DoubleTable) :=
  let ids := List.range g.inv.size
  ids.flatMap fun a => (ids.filter fun t => g.op a t == g.op t a).map (a, ·)

def χ (g : DoubleTable) (i a t : Nat) := g.chars[i]![a*g.inv.size+t]!

def valid (g : DoubleTable) (d : Data) : Bool :=
  let n := d.order
  let ids := List.range n
  g.inv.size == n && g.prod.size == n*n && g.chars.size == d.d.size &&
  (ids.all fun x =>
    g.inv[x]! < n && g.op x g.inv[x]! == 0 && g.op x 0 == x && g.op 0 x == x &&
    ids.all fun y => g.op x y < n && ids.all fun z =>
      g.op (g.op x y) z == g.op x (g.op y z)) &&
  (List.range d.d.size).all fun i =>
    g.chars[i]!.size == n*n &&
    sum d.p ids (fun a => g.χ i a 0) == scalar d.p d.d[i]! &&
    (ids.all fun a => g.χ i a a == mul d.p d.t[i]! (g.χ i a 0)) &&
    g.pairs.all fun (a,t) => (g.χ i a t).length == d.p.length

def orthogonal (g : DoubleTable) (d : Data) (i : Nat) : Bool :=
  (List.range (i+1)).all fun j =>
    (g.pairs.foldl (fun s (a,t) =>
      add s (mul d.p (g.χ i a g.inv[t]!) (g.χ j a t))) (scalar d.p 0)) ==
      scalar d.p (if i == j then d.order else 0)

def absorbs (g : DoubleTable) (d : Data) (k v : Array Nat) (den : Nat) (psi : Array Nat) : Bool :=
  den > 0 && (den == 1 || psi.size == k.size ^ 2) &&
  k.size > 0 && k[0]! == 0 && k.toList.eraseDups.length == k.size &&
  (k.all fun x => x < d.order && k.all fun y => k.contains (g.op x y)) &&
  d.boundary v && g.pairs.all fun (a,t) =>
    let fixed := (List.range d.order).foldl (fun acc x =>
      let h := k.idxOf (g.conjugate x a)
      let l := k.idxOf (g.conjugate x t)
      if h == k.size || l == k.size then acc else
      let phase := if den == 1 then 0 else (psi[h*k.size+l]! + den - psi[l*k.size+h]!) % den
      let exponent := phase * d.n
      (acc.1 && exponent % den == 0,
       add acc.2 (Nat.repeat (shift d.p) (exponent / den) (scalar d.p 1))))
      (true,scalar d.p 0)
    fixed.1 && scale k.size (sum d.p (List.range d.d.size) fun i => scale v[i]! (g.χ i a t)) ==
      fixed.2

end DoubleTable
end ModularCheck
