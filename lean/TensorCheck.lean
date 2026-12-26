/- Loaded after ModularCheck and TwistCheck. -/
namespace ModularCheck

/-- A pointed MPO entry, including all six indices and an exponent witness. -/
structure Cell where
  key : List Nat
  value : Val
  exponent : Nat
deriving Inhabited

structure PointedMPO where
  w : Twist
  p : Val
  inv : Array Nat
  cells : Array Cell

namespace PointedMPO

def entry (m : PointedMPO) (a b c : Nat) :=
  m.cells[(a*m.w.n+b)*m.w.n+c]!

/-- Input bond i goes to a⁻¹i. The physical label y acts on the right. -/
def edge (m : PointedMPO) (a i y : Nat) :=
  (m.entry a (m.w.mul m.inv[a]! i) y).exponent

def stack (m : PointedMPO) (a b i y : Nat) :=
  m.edge a i y + m.edge b (m.w.mul m.inv[a]! i) y

/-- Fix the vacuum gauge and follow the edge from the vacuum to i.
All remaining edges, including loops, are checked independently. -/
def gauge (m : PointedMPO) (a b i : Nat) :=
  (m.edge (m.w.mul a b) 0 i + 2*m.w.den - m.stack a b 0 i) % m.w.den

def valid (m : PointedMPO) : Bool :=
  let w := m.w
  let ids := List.range w.n
  w.valid && m.inv.size == w.n && m.cells.size == w.n^3 &&
  (ids.all fun a => m.inv[a]! < w.n && w.mul a m.inv[a]! == 0 &&
    ids.all fun b => m.gauge a b 0 == 0 && ids.all fun c =>
      let e := m.entry a b c
      e.key == [a,b,c,w.mul (w.mul a b) c,w.mul a b,w.mul b c] &&
      e.exponent < w.den && e.value == Nat.repeat (shift m.p) e.exponent (scalar m.p 1)) &&
  (w.allFour fun a b i y =>
    (m.stack a b i y + m.gauge a b (w.mul i y)) % w.den ==
    (m.gauge a b i + m.edge (w.mul a b) i y) % w.den) &&
  w.allFour fun a b c i =>
    (m.gauge b c (w.mul m.inv[a]! i) + m.gauge a (w.mul b c) i) % w.den ==
    (w.phase a b c + m.gauge a b i + m.gauge (w.mul a b) c i) % w.den

end PointedMPO

-- Structural recursion keeps sorting reducible by the kernel.
private def insertIndex (i : Nat) : List Nat → List Nat
  | [] => [i]
  | j :: js => if i ≤ j then i :: j :: js else j :: insertIndex i js

/-- The unnormalized projector column is the multiset of images, with all
stabilizer multiplicities retained. Encode a flat pair (x,h) by x·|G|+h. -/
def DoubleTable.column (g : DoubleTable) (l r : List Nat) (x h : Nat) :=
  (l.flatMap fun k => r.map fun t =>
    g.op (g.op k x) g.inv[t]! * g.inv.size + g.conjugate g.inv[k]! h).foldr insertIndex []

/-- Count the distinct columns. Their nonempty supports partition the flat
basis, so they are independent. This also checks that the supports are the
double cosets when holonomy is restricted to the identity. -/
def DoubleTable.rank (g : DoubleTable) (l r : List Nat) (full : Bool) (expected : Nat) : Bool :=
  let n := g.inv.size
  let sub := fun (s : List Nat) => s.contains 0 && s.eraseDups.length == s.length &&
    s.all fun x => x < n && s.all fun y => s.contains (g.op x y)
  let basis := (List.range n).flatMap fun x =>
    ((if full then l else [0]).filter fun h => r.contains (g.conjugate x h)).map (x, ·)
  let cols := (basis.map fun (x,h) => g.column l r x h).eraseDups
  sub l && sub r && cols.length == expected && cols.all (fun c => !c.isEmpty) &&
    (cols.flatMap List.eraseDups).foldr insertIndex [] == (basis.map fun (x,h) => x*n+h).foldr insertIndex []

end ModularCheck
