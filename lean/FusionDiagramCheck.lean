
/-! Multiplicity-free string diagrams over a cyclotomic field. The input tables contain
local symbols only. Comb bases, whiskering and every composite are computed here. -/
namespace FusionDiagramCheck

structure Q where
  num : ModularCheck.Val
  den : Nat

structure Move where
  e : Nat
  d : Nat
  c : Nat
  f : Q
  g : Q

structure Tables where
  p : ModularCheck.Val
  n : Nat
  rank : Nat
  product : Nat → Nat → List Nat
  moves : Nat → Nat → Nat → List Move
  braid : Nat → Nat → Nat → Option (Q × Q)

def Q.valid (x : Q) (t : Tables) := x.den != 0 && x.num.length == t.p.length
def Q.same (x y : Q) := ModularCheck.scale y.den x.num == ModularCheck.scale x.den y.num
def Q.add (x y : Q) : Q :=
  ⟨ModularCheck.add (ModularCheck.scale y.den x.num) (ModularCheck.scale x.den y.num), x.den*y.den⟩
def Q.mul (x y : Q) (t : Tables) : Q := ⟨ModularCheck.mul t.p x.num y.num, x.den*y.den⟩
def Q.conj (x : Q) (t : Tables) : Q := ⟨ModularCheck.star t.p t.n x.num, x.den⟩
def unit (t : Tables) : Q := ⟨ModularCheck.scalar t.p 1, 1⟩

abbrev Path := List Nat
/-- The initial charge is implicit. A path records the charge after each wire. -/
def paths (t : Tables) : Nat → List Nat → List Path
  | _, [] => [[]]
  | l, a::w => (t.product l a).flatMap fun e => (paths t e w).map (e :: ·)

structure Edge where
  src : Path
  dst : Path
  weight : Q
abbrev Matrix := List Edge

def ident (t : Tables) (basis : List Path) : Matrix :=
  basis.map fun s => ⟨s, s, unit t⟩

def comp (t : Tables) (x y : Matrix) : Matrix :=
  x.flatMap fun m => y.filterMap fun n =>
    if m.dst == n.src then some ⟨m.src,n.dst,m.weight.mul n.weight t⟩ else none

def scale (t : Tables) (q : Q) (x : Matrix) : Matrix :=
  x.map fun m => { m with weight := q.mul m.weight t }

def entry (t : Tables) (x : Matrix) (i j : Path) : Q :=
  x.foldl (fun s m => if m.src == i && m.dst == j then s.add m.weight else s)
    ⟨ModularCheck.scalar t.p 0, 1⟩

def same (t : Tables) (x y : Matrix) : Bool :=
  (x ++ y).all fun m => (entry t x m.src m.dst).same (entry t y m.src m.dst)

def Tables.shape (t : Tables) : Bool :=
  let ids := List.range t.rank
  t.rank > 0 && t.n > 0 && !t.p.isEmpty && ids.all fun a =>
    t.product 0 a == [a] && t.product a 0 == [a] && ids.all fun b =>
      let cs := t.product a b
      !cs.isEmpty && cs.eraseDups == cs && cs.all (· < t.rank)

/-- Check both inverse equations on complete channel spaces, including omitted zeros. -/
def movesValid (t : Tables) (a b : Nat) : Bool :=
  (List.range t.rank).all fun l =>
    let x := paths t l [a,b]
    let y := (t.product a b).flatMap fun c => (t.product l c).map fun d => [c,d]
    let ms := t.moves l a b
    let f : Matrix := ms.map fun m => ⟨[m.e,m.d],[m.c,m.d],m.f⟩
    let g : Matrix := ms.map fun m => ⟨[m.c,m.d],[m.e,m.d],m.g⟩
    let keys := ms.map fun m => (m.e,m.d,m.c)
    keys.eraseDups == keys &&
    (ms.all fun m => m.f.valid t && m.g.valid t && x.contains [m.e,m.d] && y.contains [m.c,m.d]) &&
    (l != 0 || same t f ((t.product a b).map fun c => ⟨[a,c],[c,c],unit t⟩)) &&
    same t (comp t f g) (ident t x) && same t (comp t g f) (ident t y)

def braidValid (t : Tables) (a b : Nat) : Bool :=
  (t.product a b).all fun c =>
    (t.product b a).contains c && match t.braid a b c with
    | none => false
    | some (r,s) => r.valid t && s.valid t && (r.mul s t).same (unit t)

def pentagon (t : Tables) (a b c d : Nat) : Bool :=
  let short : Matrix := (t.product a b).flatMap fun p =>
    (t.moves p c d).flatMap fun m =>
      (t.moves a b m.c).filterMap fun n =>
        if n.e == p && n.d == m.d then
          some ⟨[p,m.e,m.d],[m.c,n.c],m.f.mul n.f t⟩ else none
  let long : Matrix := (t.moves a b c).flatMap fun m =>
    (t.moves a m.c d).flatMap fun n =>
      if n.e != m.d then [] else
      (t.moves b c d).filterMap fun o =>
        if o.e == m.c && o.d == n.c then
          some ⟨[m.e,m.d,n.d],[o.c,n.c],(m.f.mul n.f t).mul o.f t⟩ else none
  same t short long

def hexagon (t : Tables) (a b c : Nat) (inv : Bool) : Bool :=
  let r := fun i j k =>
    if inv then ((t.braid j i k).map Prod.snd).getD (unit t)
    else ((t.braid i j k).map Prod.fst).getD (unit t)
  let short : Matrix := (t.moves b a c).map fun m =>
    ⟨[m.e,m.d],[m.c,m.d],((r a b m.e).mul m.f t).mul (r a c m.c) t⟩
  let long : Matrix := (t.moves a b c).flatMap fun m =>
    (t.moves b c a).filterMap fun n =>
      if n.e == m.c && n.d == m.d then
        some ⟨[m.e,m.d],[n.c,n.d],(m.f.mul (r a m.c m.d) t).mul n.f t⟩ else none
  same t short long

def Tables.valid (t : Tables) : Bool :=
  let ids := List.range t.rank
  let braided := ids.any fun a => ids.any fun b =>
    (t.product a b).any fun c => (t.braid a b c).isSome
  t.shape && ids.all fun a => ids.all fun b =>
    movesValid t a b && (!braided || braidValid t a b) && ids.all fun c =>
      (!braided || (hexagon t a b c false && hexagon t a b c true)) &&
      ids.all fun d => pentagon t a b c d

def wire (c : Nat) := if c == 0 then [] else [c]
def vertex (t : Tables) (l a b c : Nat) (split : Bool) : Matrix :=
  (t.moves l a b).filterMap fun m =>
    if m.c != c then none else
    let src := (if a == 0 then [] else [m.e]) ++ (if b == 0 then [] else [m.d])
    let dst := if c == 0 then [] else [m.d]
    some (if split then ⟨dst,src,m.g⟩ else ⟨src,dst,m.f⟩)

def cross (t : Tables) (l a b : Nat) (inv : Bool) : Matrix :=
  (t.product a b).flatMap fun c =>
    match (if inv then t.braid b a c else t.braid a b c) with
    | none => []
    | some (r,s) => scale t (if inv then s else r)
        (comp t (vertex t l a b c false) (vertex t l b a c true))

inductive Expr where
  | id (w : List Nat)
  | zero (src dst : List Nat)
  | vertex (a b c : Nat) (split : Bool)
  | cross (a b : Nat) (inv : Bool)
  | comp (x y : Expr)
  | tensor (x y : Expr)
  | add (x y : Expr)
  | scale (q : Q) (x : Expr)
  | adj (x : Expr)

def Expr.hom (t : Tables) : Expr → Option (List Nat × List Nat)
  | .id w => if w.all (fun a => 0 < a && a < t.rank) then some (w,w) else none
  | .zero u v => if (u ++ v).all (fun a => 0 < a && a < t.rank) then some (u,v) else none
  | .vertex a b c split => do
    guard (a < t.rank && b < t.rank && (t.product a b).contains c && movesValid t a b)
    let w := wire a ++ wire b
    return if split then (wire c,w) else (w,wire c)
  | .cross a b _ => do
    guard (a < t.rank && b < t.rank && movesValid t a b && movesValid t b a &&
      braidValid t a b && braidValid t b a)
    return (wire a ++ wire b,wire b ++ wire a)
  | .comp x y => do
    let (u,v) ← x.hom t
    let (w,z) ← y.hom t
    guard (v == w)
    return (u,z)
  | .tensor x y => do
    let (u,v) ← x.hom t
    let (w,z) ← y.hom t
    return (u ++ w,v ++ z)
  | .add x y => do
    let a ← x.hom t
    guard (some a == y.hom t)
    return a
  | .scale q x => if q.valid t then x.hom t else none
  | .adj x => (x.hom t).map Prod.swap

/-- A spectator on the left contributes its final charge to the right box.
Adjoints exchange dual vertices, including in a non-unitary choice of gauge. -/
def eval (t : Tables) : Expr → Nat → Bool → Matrix
  | .id w,l,_ => ident t (paths t l w)
  | .zero ..,_,_ => []
  | .vertex a b c split,l,dag => vertex t l a b c (split != dag)
  | .cross a b inv,l,dag => if dag then cross t l b a (!inv) else cross t l a b inv
  | .comp x y,l,dag =>
    let m := eval t x l dag
    let n := eval t y l dag
    if dag then comp t n m else comp t m n
  | .tensor x y,l,dag =>
    (eval t x l dag).flatMap fun m =>
      (eval t y (m.src.getLast?.getD l) dag).map fun n =>
        ⟨m.src ++ n.src, m.dst ++ n.dst, m.weight.mul n.weight t⟩
  | .add x y,l,dag => eval t x l dag ++ eval t y l dag
  | .scale q x,l,dag => scale t (if dag then q.conj t else q) (eval t x l dag)
  | .adj x,l,dag => eval t x l (!dag)

def equal (t : Tables) (x y : Expr) : Bool :=
  t.valid && (x.hom t).isSome && x.hom t == y.hom t &&
  same t (eval t x 0 false) (eval t y 0 false)

/-- Equality of the linear maps in the left comb basis. The coefficients are
represented by their integer vectors with common denominators cleared. -/
def Equivalent (t : Tables) (x y : Expr) : Prop :=
  t.valid = true ∧ (x.hom t).isSome = true ∧ x.hom t = y.hom t ∧
  ∀ i j : Path,
    let a := entry t (eval t x 0 false) i j
    let b := entry t (eval t y 0 false) i j
    ModularCheck.scale b.den a.num = ModularCheck.scale a.den b.num

private theorem absent (t : Tables) (x : Matrix) (i j : Path)
    (h : ∀ m ∈ x, m.src = i → m.dst ≠ j) :
    entry t x i j = ⟨ModularCheck.scalar t.p 0, 1⟩ := by
  induction x with
  | nil => rfl
  | cons m x ih =>
    have hm := h m List.mem_cons_self
    have hz : (m.src == i && m.dst == j) = false := by
      simp
      exact hm
    unfold entry
    rw [List.foldl_cons, ite_eq_right (by simp [hz])]
    exact ih (fun a ha => h a (List.mem_cons_of_mem m ha))

theorem sound (t : Tables) (x y : Expr) (ok : equal t x y = true) : Equivalent t x y := by
  simp only [equal, Bool.and_eq_true, beq_iff_eq, same, List.all_eq_true] at ok
  refine ⟨ok.1.1.1, ok.1.1.2, ok.1.2, ?_⟩
  intro i j
  let a := eval t x 0 false
  let b := eval t y 0 false
  by_cases present : ∃ m ∈ a ++ b, m.src = i ∧ m.dst = j
  · obtain ⟨m,hm,rfl,rfl⟩ := present
    exact eq_of_beq (ok.2 m hm)
  · have ha := absent t a i j (fun m hm hi hj =>
      present ⟨m, List.mem_append_left _ hm, hi, hj⟩)
    have hb := absent t b i j (fun m hm hi hj =>
      present ⟨m, List.mem_append_right _ hm, hi, hj⟩)
    dsimp only [a,b] at ha hb
    dsimp only
    rw [ha,hb]

end FusionDiagramCheck
