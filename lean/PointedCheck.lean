
namespace ModularCheck

/- The strict pointed presentation of the untwisted cyclic double.
   Simple objects have coordinates (flux, charge). All phases below are
   exponents modulo q, including the tensorator of a braided permutation. -/
structure Plane where
  q : Nat
  flux : Array Nat
  charge : Array Nat

namespace Plane

def x (p : Plane) (a : Nat) := p.flux[a / p.q]!
def y (p : Plane) (a : Nat) := p.charge[a % p.q]!
def braid (p : Plane) (a b : Nat) := p.y a * p.x b % p.q

def prod (d : Data) (a b : Nat) := ((d.fusion[a]!)[b]!.headD (0, 0)).1

/-- Check the coordinates, fusion, twist and inverse double braiding (the S convention).
The two hexagons are bilinearity of the displayed bicharacter. -/
def presentation (p : Plane) (d : Data) : Bool :=
  let q := p.q
  let ids := List.range d.d.size
  let phase := fun k => power d.p (shift d.p (scalar d.p 1)) (k * (d.n / q))
  let coordinates := fun v : Array Nat =>
    v.size == q && v[0]! == 0 && v.toList.eraseDups.length == q && v.toList.all (· < q)
  q > 0 && d.n % q == 0 && d.d.size == q*q &&
  coordinates p.flux && coordinates p.charge && ids.all fun a =>
    d.d[a]! == scalar d.p 1 && d.t[a]! == phase (p.braid a a) &&
    ids.all fun b =>
      let c := prod d a b
      (d.fusion[a]!)[b]! == [(c, 1)] &&
      p.x c == (p.x a + p.x b) % q && p.y c == (p.y a + p.y b) % q &&
      (d.s[a]!)[b]! == phase ((2*q - p.braid a b - p.braid b a) % q)

/-- Multiplication on the support has all structure constants 1.
Check the subgroup and braided commutativity, then the free action and its
orbits. Each orbit is a simple graded right module with translation action. -/
def algebra (p : Plane) (d : Data) (v : Array Nat) : Bool :=
  let ids := List.range d.d.size
  let h := ids.filter fun a => v[a]! == 1
  v.size == d.d.size && v[0]! == 1 && v.toList.all (· ≤ 1) && h.length == p.q &&
  h.all fun a => v[d.dual[a]!]! == 1 && prod d a d.dual[a]! == 0 &&
    prod d 0 a == a && prod d a 0 == a &&
    h.all fun b => v[prod d a b]! == 1 && p.braid a b == 0 &&
      h.all fun c => prod d (prod d a b) c == prod d a (prod d b c)

/-- The separability section on c is the average of pairs (x, -x+c).
Check that multiplication splits it and that either action carries its
support bijectively onto the support of the translated average. -/
def splits (d : Data) (v : Array Nat) : Bool :=
  let h := (List.range d.d.size).filter fun a => v[a]! == 1
  let sectionAt := fun c => h.map fun x => (x, prod d d.dual[x]! c)
  h.all fun c =>
    let pairs := sectionAt c
    (pairs.all fun (x,y) => v[y]! == 1 && prod d x y == c) &&
    h.all fun a =>
      let left := pairs.map fun (x,y) => (prod d a x, y)
      let right := pairs.map fun (x,y) => (x, prod d y a)
      left.eraseDups.length == h.length && right.eraseDups.length == h.length &&
      left.all (sectionAt (prod d a c)).contains && right.all (sectionAt (prod d c a)).contains

def orbits (d : Data) (v : Array Nat) (b : Boundary) : Bool :=
  let ids := List.range d.d.size
  let h := ids.filter fun a => v[a]! == 1
  ids.all fun a =>
    let orbit := h.map (prod d a)
    orbit.eraseDups.length == h.length && b.branch[a]!.toList.sum == 1 &&
    ids.all fun c => (b.branch[a]! == b.branch[c]!) == orbit.contains c

def tensorator (p : Plane) (π : Array Nat) (i k : Nat) :=
  let e := p.charge.toList.idxOf (1 % p.q)
  let m := p.flux.toList.idxOf (1 % p.q) * p.q
  let u := p.braid π[m]! π[e]!
  u * p.x i * p.y k % p.q

/-- The tensorator must restrict to the identity on every subgroup
algebra if the bare permutation is to carry its multiplication. -/
def transports (p : Plane) (d : Data) (π : Array Nat) (vs : Array (Array Nat)) : Bool :=
  vs.toList.all fun v =>
    let h := (List.range d.d.size).filter fun a => v[a]! == 1
    p.algebra d v && h.all fun a => h.all fun b => p.tensorator π a b == 0

/-- The square for a braided permutation. -/
def liftRow (p : Plane) (d : Data) (π : Array Nat) (a : Nat) : Bool :=
  let j := p.tensorator π
  j 0 a == 0 && j a 0 == 0 && (List.range d.d.size).all fun b =>
    π[prod d a b]! == prod d π[a]! π[b]! &&
    (j a b + p.braid a b) % p.q == (p.braid π[a]! π[b]! + j b a) % p.q

/-- All triples follow from the linear coordinates of each pair.
This proves the pentagon even in the standalone Std certificate. -/
private theorem bilinear (u x y v w q : Nat) :
    (u*x*v % q + u*((x+y) % q)*w % q) % q =
      (u*y*w % q + u*x*((v+w) % q) % q) % q := by
  have t : u*((x+y) % q)*w % q = u*(x+y)*w % q := by
    rw [Nat.mul_right_comm u _ w,Nat.mul_mod_mod,Nat.mul_right_comm]
  rw [t,Nat.mul_mod_mod]
  simp only [Nat.mod_add_mod,Nat.add_mod_mod,Nat.mul_add,Nat.add_mul]
  ac_rfl

def Pentagon (p : Plane) (d : Data) (π : Array Nat) : Prop :=
  ∀ a b c : Fin d.d.size,
    (p.tensorator π a b + p.tensorator π (prod d a b) c) % p.q =
    (p.tensorator π b c + p.tensorator π a (prod d b c)) % p.q

theorem pentagon (p : Plane) (d : Data) (π : Array Nat)
    (linear : ∀ a b : Fin d.d.size,
      p.x (prod d a b) = (p.x a + p.x b) % p.q ∧
      p.y (prod d a b) = (p.y a + p.y b) % p.q) :
    p.Pentagon d π := by
  intro a b c
  unfold tensorator
  rw [(linear a b).1,(linear b c).2]
  exact bilinear _ _ _ _ _ _

end Plane
end ModularCheck

/-- Image of every listed multiplicity vector, including the sentinel when
no member of the list has the required multiplicities. -/
def ModularCheck.Data.boundaryAction (d : ModularCheck.Data)
    (π : Array Nat) (vs : Array (Array Nat)) (images : Array Nat) : Bool :=
  let ids := List.range d.d.size
  images.size == vs.size && vs.toList.all (fun v => v.size == d.d.size) &&
    (List.range vs.size).all fun i =>
      images[i]! == vs.toList.findIdx (fun w => ids.all fun a => (vs[i]!)[a]! == w[π[a]!]!)
