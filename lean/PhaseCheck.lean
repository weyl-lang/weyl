/-- Decode a diagonal T matrix in its cyclotomic field before comparing
two spectra up to relabelling. -/
def rootExponents (n : Nat) (p : List Int) (t : Array (List Int)) (e : List Nat) : Bool :=
  n > 0 && e.length == t.size && (t.toList.zip e).all fun (x,k) =>
    k < n && x == Nat.repeat (PhaseA.ModularCheck.shift p) k (PhaseA.ModularCheck.scalar p 1)
