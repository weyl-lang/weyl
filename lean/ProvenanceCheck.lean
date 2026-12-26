
namespace ModularCheck

namespace DoubleTable

/-- DPR multiplier in units of one period divided by `w.den`. -/
def theta (g : DoubleTable) (w : Twist) (a x y : Nat) : Int :=
  (w.phase a x y : Int) + w.phase x y (g.conjugate (g.op x y) a) -
    w.phase x (g.conjugate x a) y

def rotate (d : Data) (w : Twist) (e : Int) (v : Val) : Val :=
  Nat.repeat (shift d.p) ((e % (w.den : Int)).toNat * (d.n / w.den)) v

/-- Check conjugacy transport, including the multiplier for twisted doubles.
For every flux, the row is zero off its support. On its support the restriction to
the centralizer has character norm one and satisfies the twisted convolution law. -/
def character (g : DoubleTable) (d : Data) (w : Twist) (i : Nat) : Bool :=
  let xs := List.range g.inv.size
  let zero := scalar d.p 0
  let twisted := w.den != 1
  xs.all fun a =>
    let z := xs.filter fun x => g.op x a == g.op a x
    let deg := g.χ i a 0
    let supported := deg != zero
    (if supported then
      deg == scalar d.p (deg.headD 0) && deg.headD 0 > 0 &&
      sum d.p z (fun x => mul d.p (g.χ i a x) (star d.p d.n (g.χ i a x))) ==
        scalar d.p z.length
    else z.all fun x => g.χ i a x == zero) &&
    (z.all fun h =>
      -- This turns the Hermitian pairing in doubleTrace into the inverse pairing
      -- in DoubleBoundary.boundary_multiplicity for untwisted doubles.
      (twisted || g.χ i a g.inv[h]! == star d.p d.n (g.χ i a h)) &&
      (!supported ||
        mul d.p deg (sum d.p z fun x =>
          let y := g.op g.inv[x]! h
          let v := mul d.p (g.χ i a x) (g.χ i a y)
          if twisted then rotate d w (-g.theta w a x y) v else v) ==
        scale z.length (g.χ i a h)) &&
      xs.all fun x =>
        let k := g.conjugate x h
        let v := g.χ i (g.conjugate x a) k
        g.χ i a h == if twisted then rotate d w (g.theta w a h x - g.theta w a x k) v else v)

/-- The normalisation is fixed by the group order. `s` stores |G| times normalized S.
The diagonal character values and dimensions are checked by DoubleTable.valid. -/
def doubleTrace (g : DoubleTable) (d : Data) (i : Nat) : Bool :=
  let pairs := g.pairs.filter fun (a,x) => g.χ i a x != scalar d.p 0
  (List.range d.d.size).all fun j =>
    (d.s[i]!)[j]! == star d.p d.n (pairs.foldl (fun s (a,x) =>
      add s (mul d.p (g.χ i a x) (g.χ j x a))) (scalar d.p 0)) &&
    (j > i || (pairs.foldl (fun s (a,x) =>
      add s (mul d.p (star d.p d.n (g.χ i a x)) (g.χ j a x))) (scalar d.p 0)) ==
      scalar d.p (if i == j then g.inv.size else 0))

end DoubleTable

end ModularCheck
