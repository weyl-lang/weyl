import Std

/-- Declared support, operator support, cyclotomic order, local dimension.
The two unitary identities are verified in the contraction certificates. -/
abbrev GateShape := List Nat × List Nat × Nat × Nat

def circuitShape (layers : List (List GateShape)) (depth width : Nat) : Bool :=
  let gates := layers.flatten
  layers.length == depth &&
  gates.foldl (fun w g => max w g.1.length) 0 == width &&
  (gates.map fun g => g.2.2).eraseDups.length ≤ 1 &&
  layers.all fun layer =>
    let occupied := layer.flatMap Prod.fst
    occupied.eraseDups.length == occupied.length &&
    layer.all fun (declared,actual,_,_) => actual.all declared.contains
