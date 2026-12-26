
/-! A three-site closed loop acts on the admissible inner edge states for fixed
outer edges. The row is the output state, the column is the input state.
The pivotal orientation of the loop puts the dual label on the three cells. -/
namespace MpoCheck
open FusionDiagramCheck
variable {n : Nat}

structure Input (n : Nat) where
  pointed : Bool
  data : Tables
  base : Q
  exponent : Nat → Nat → Nat → Nat
  sectors : Array (Array Matrix)

def zero (t : Tables) : Q := ⟨ModularCheck.scalar t.p 0, 1⟩

def cell (t : Tables) (s o b i prev out : Nat) : Q :=
  match (t.moves s o b).find? (fun m => m.d == i && m.e == prev && m.c == out) with
  | none => zero t
  | some m => m.f

/-- Contract the three F-symbols on a closed path. -/
def coefficient (t : Tables) (s : Nat) : Path → Path → Path → Q
  | [a,b,c], [i,j,k], [x,y,z] =>
    let u := cell t s z a i k x
    if u.same (zero t) then u else
    let v := cell t s x b j i y
    let w := cell t s y c k j z
    (u.mul v t).mul w t
  | _,_,_ => zero t

def basis (t : Tables) (outer : Path) : List Path :=
  (List.range t.rank).flatMap fun s =>
    (paths t s outer).filter fun p => p.getLast? == some s

def contract (t : Tables) (outer : Path) (states : List Path) (s : Nat) : Matrix :=
  states.flatMap fun i => states.filterMap fun j =>
    let q := coefficient t s outer i j
    if q.same (zero t) then none else some ⟨i,j,q⟩

def weight (u : Input n) (outer inner : Path) : Q :=
  let count := match outer,inner with
  | [a,b,c],[i,j,k] => u.exponent k a i + u.exponent i b j + u.exponent j c k
  | _,_ => 0
  Nat.repeat (fun q => q.mul u.base u.data) (count/2) (unit u.data)

/-- The diagonal configuration metric is needed for the rational gauges.
Check η O_{ā} = O_a† η, clearing the metric denominator at each site. -/
def dagger (u : Input n) (outer : Path) (x y : Matrix) : Bool :=
  let t := u.data
  let left := y.map fun m => { m with weight := (weight u outer m.dst).mul m.weight t }
  let right := x.map fun m =>
    ⟨m.dst,m.src,(m.weight.conj t).mul (weight u outer m.dst) t⟩
  same t left right

def sector (f : FusionCheck.Table n) (u : Input n) (outer : Path) (ops : Array Matrix) : Bool :=
  let t := u.data
  let states := basis t outer
  let m := fun a : Fin n => ops[a.val]!
  let labels := List.finRange n
  ops.size == n && (states.all fun p => !((weight u outer p).same (zero t))) &&
  same t (m f.unit) (ident t states) && labels.all fun a =>
    let x := m a
    (x.all fun e => e.weight.valid t && states.contains e.src && states.contains e.dst) &&
    same t x (contract t outer states (f.dual a).val) &&
    dagger u outer x (m (f.dual a)) &&
    labels.all fun b => same t (comp t (m b) x) ((f.out a b).flatMap m)

/-- In the untwisted pointed case, every admissible cell has weight one
and its output edge is the left translate of its input edge. -/
def label (f : FusionCheck.Table n) (a b : Fin n) := (f.out a b).headD f.unit

def action (f : FusionCheck.Table n) (a : Fin n) (i : Nat) : Nat :=
  if h : i < n then (label f a ⟨i,h⟩).val else i

structure LabelLaws (f : FusionCheck.Table n) : Prop where
  single : ∀ a b, f.out a b = [label f a b]
  unit : ∀ i : Fin n, action f f.unit i.val = i.val
  dual : ∀ a (i : Fin n), action f (f.dual a) (action f a i.val) = i.val
  mul : ∀ a b (i : Fin n), action f a (action f b i.val) = action f (label f a b) i.val

structure PermutationLaws (f : FusionCheck.Table n) : Prop where
  single : ∀ a b, f.out a b = [label f a b]
  unit : ∀ p : Path, p.map (action f f.unit) = p
  dual : ∀ a (p : Path), (p.map (action f a)).map (action f (f.dual a)) = p
  mul : ∀ a b (p : Path), (p.map (action f b)).map (action f a) = p.map (action f (label f a b))

theorem LabelLaws.onPaths {f : FusionCheck.Table n} (h : LabelLaws f) : PermutationLaws f where
  single := h.single
  unit p := by
    have h1 : action f f.unit = id := by
      funext i
      by_cases hi : i < n
      · exact h.unit ⟨i,hi⟩
      · simp [action, hi]
    rw [h1,List.map_id]
  dual a p := by
    have hi : action f (f.dual a) ∘ action f a = id := by
      funext i
      by_cases hb : i < n
      · exact h.dual a ⟨i,hb⟩
      · simp [action,hb]
    rw [List.map_map, hi, List.map_id]
  mul a b p := by
    have hm : action f a ∘ action f b = action f (label f a b) := by
      funext i
      by_cases hb : i < n
      · exact h.mul a b ⟨i,hb⟩
      · simp [action,hb]
    rw [List.map_map,hm]

def translations (f : FusionCheck.Table n) (t : Tables) (outer : Path) (ops : Array Matrix) : Bool :=
  let states := basis t outer
  ops.size == n && (List.finRange n).all fun a =>
    let edges := ops[a.val]!
    decide ((edges.map Edge.src).Perm states) && decide ((edges.map Edge.dst).Perm states) &&
    edges.all fun e =>
      e.dst == e.src.map (action f a) && e.weight.valid t && e.weight.same (unit t)

def linked (f : FusionCheck.Table n) (u : Input n) : Bool :=
  let t := u.data
  let labels := List.finRange n
  t.valid && t.rank == n && f.unit.val == 0 && u.base.valid t &&
  u.base.same (u.base.conj t) && !(u.base.same (zero t)) &&
  (!u.pointed || u.base.same (unit t)) && u.sectors.size == n*n*n && labels.all fun a => labels.all fun b =>
    t.product a.val b.val == (f.out a b).map Fin.val &&
    if !u.pointed then movesValid t a.val b.val else
      labels.all fun c =>
        u.exponent a.val b.val c.val == 0 &&
        match t.moves a.val b.val c.val with
        | [m] =>
          m.e == (label f a b).val && m.c == (label f b c).val &&
          m.d == (label f (label f a b) c).val && m.f.valid t && m.g.valid t &&
          m.f.same (unit t) && m.g.same (unit t)
        | _ => false

/-- Pull an MPO through one recoupling tensor. Enumerate the two external
fusion trees and sum over all middle channels of the longer path. -/
def pentagon (t : Tables) (a b c : Nat) : Bool :=
  (List.range t.rank).all fun d =>
    (t.product a b).all fun p =>
      (t.product p c).all fun q =>
        (t.product q d).all fun u =>
          (t.product c d).all fun s =>
            (t.product b s).all fun r =>
              !(t.product a r).contains u ||
              let lhs := (cell t p c d u q s).mul (cell t a b s u p r) t
              let rhs := (t.product b c).foldl (fun sum x =>
                let f := cell t a b c q p x
                let g := cell t a x d u q r
                let h := cell t b c d r x s
                sum.add ((f.mul g t).mul h t)) (zero t)
              lhs.same rhs

def atIndex (f : FusionCheck.Table n) (u : Input n) (k : Nat) : Bool :=
  if u.pointed then (List.range n).all fun c =>
    translations f u.data [k / n, k % n, c] u.sectors[k*n+c]!
  else pentagon u.data (k / n / n) (k / n % n) (k % n) &&
    sector f u [k / n / n, k / n % n, k % n] u.sectors[k]!

/-- Split the proof at each sector, keeping the kernel's reduction cache local. -/
def checked (f : FusionCheck.Table n) (u : Input n) : Nat → Prop
  | 0 => True
  | k+1 => atIndex f u k = true ∧ checked f u k

structure Valid (f : FusionCheck.Table n) (u : Input n) : Prop where
  fusion : f.Valid
  permutations : if u.pointed then PermutationLaws f else True
  symbols : linked f u = true
  sectors : checked f u (if u.pointed then n*n else n*n*n)

/-- Extend the supplied physical loops linearly to a Gaussian-rational
combination. Keep the real and imaginary coefficients separate, even in
fields where i is absent. -/
def image (f : FusionCheck.Table n) (u : Input n) (_ : Valid f u)
    (v : FusionCheck.Vector n) (outer : Fin (n*n*n)) (i j : Path) : Q × Q :=
  let t := u.data
  let scaleQ := fun (q : Q) (x : Rat) => q.mul ⟨ModularCheck.scalar t.p x.num, x.den⟩ t
  (List.finRange n).foldl (fun acc a =>
    let q := entry t (u.sectors[outer.val]!)[a.val]! i j
    (acc.1.add (scaleQ q (v a).1), acc.2.add (scaleQ q (v a).2))) (zero t, zero t)

end MpoCheck
