import Std

namespace RibbonCheck

abbrev Value := List Rat
abbrev Equation := List (Value × List Nat)

def add {α : Type} [Add α] (a b : List α) : List α := a.zipWith (· + ·) b

def mul {α : Type} [OfNat α 0] [Add α] [Sub α] [Mul α] (phi a b : List α) : List α :=
  a.foldr (fun c acc =>
    let high := acc.getLast?.getD 0
    let shift := (0 :: acc.dropLast).zipWith (fun x y => x - high * y) phi
    add (b.map (c * ·)) shift) (List.replicate phi.length 0)

def holds (phi : Value) (point : Array Value) (eqn : Equation) : Bool :=
  let zero := List.replicate phi.length (0 : Rat)
  let sum := eqn.foldl (fun acc (c, vars) =>
    add acc (vars.foldl (fun v i => mul phi v point[i]!) c)) zero
  sum.all (· == 0)

end RibbonCheck

namespace RibbonCheck

abbrev Term := Value × List Nat
abbrev Trace := List (Nat × Term)

def below (x y : List Nat) : Bool :=
  decide (x.sum < y.sum ∨ x.sum = y.sum ∧ y.reverse < x.reverse)

def collect (terms : Equation) : Equation :=
  terms.foldl (fun acc t =>
    let (same, rest) := acc.partition fun u => u.2 == t.2
    let c := same.foldl (fun v u => add v u.1) t.1
    if c.all (· == 0) then rest else (c,t.2) :: rest) []

def multiple (phi : Value) (t : Term) (p : Equation) : Equation :=
  p.map fun (c,m) => (mul phi t.1 c,t.2.zipWith (· + ·) m)

def represented (phi : Value) (p : Equation) (B : Array Equation) (tr : Trace)
    (bound : Option (List Nat)) : Bool :=
  (tr.all fun (i,c,m) => i < B.size && c.length == phi.length &&
    B[i]!.all fun (_,x) => m.length == x.length &&
      bound.all (fun b => below (m.zipWith (· + ·) x) b)) &&
  (collect (p ++ tr.flatMap fun (i,c,m) => multiple phi (c.map (· * (-1)),m) B[i]!)).isEmpty

def critical (phi : Value) (B : Array Equation) (i j : Nat) (tr : Trace) : Bool :=
  match B[i]!, B[j]! with
  | (c,m) :: f, (d,n) :: g =>
    let l := m.zipWith max n
    represented phi (multiple phi (d,l.zipWith (· - ·) m) f ++
      multiple phi (c.map (· * (-1)),l.zipWith (· - ·) n) g) B tr (some l)
  | _, _ => false

def wellFormed (phi : Value) (vars : Nat) (G B : Array Equation) : Bool :=
  let valid := fun p : Equation => p.all fun (c,m) =>
    c.length == phi.length && m.length == vars && c.any (· != 0)
  !phi.isEmpty && G.all valid &&
  (B.all fun p => valid p && match p with
    | [] => false
    | (c,m) :: tail => c == 1 :: List.replicate (phi.length - 1) 0 &&
      tail.all (fun (_,n) => below n m))

def basisRow (phi : Value) (G B : Array Equation) (i : Nat)
    (reverse : Trace) (pairs : Array Trace) : Bool :=
  i < B.size && represented phi B[i]! G reverse none && pairs.size == i &&
    (List.range i).all fun j => critical phi B i j pairs[j]!

abbrev Contraction := List (List Int) × List (List Int)

def contractions (degree : Nat) (rows : List Contraction) : Bool :=
  let sum := fun terms : List (List Int) => terms.foldl add (List.replicate degree (0 : Int))
  degree > 0 && rows.all fun (lhs,rhs) =>
    (lhs ++ rhs).all (fun v => v.length == degree) && sum lhs == sum rhs

end RibbonCheck
