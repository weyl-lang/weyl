import Std

namespace ModularCheck

abbrev Val := List Int
def scalar (p : Val) (n : Int) : Val := n :: List.replicate (p.length - 1) 0
def scale (n : Nat) (x : Val) := x.map (fun a => (n : Int) * a)
def add (a b : Val) := a.zipWith (· + ·) b
/-- Multiplication by `ζ`, reduced by the monic polynomial with lower coefficients `p`. -/
def shift (p a : Val) : Val :=
  let h := a.getLast?.getD 0
  if h == 0 then 0 :: a.dropLast else (0 :: a.dropLast).zipWith (fun x y => x - h * y) p
/-- Horner's scheme from the highest nonzero coefficient on. The kernel evaluates this, so
zero coefficients, which are most of them, cost nothing but a shift. -/
def mulFrom (p b : Val) : Val → Option Val
  | [] => none
  | c :: a => match mulFrom p b a with
    | none => if c == 0 then none else some (b.map (c * ·))
    | some v => some (if c == 0 then shift p v else add (b.map (c * ·)) (shift p v))
def mul (p a b : Val) : Val := (mulFrom p b a).getD (scalar p 0)
def power (p x : Val) (n : Nat) : Val :=
  Nat.repeat (mul p x) n (scalar p 1)
def star (p : Val) (n : Nat) (x : Val) : Val :=
  let z := power p (shift p (scalar p 1)) (n-1)
  x.foldr (fun c v => add (scalar p c) (mul p z v)) (scalar p 0)

/-- Modular data over `ℚ(ζₙ)`, with `s` scaled by the total dimension `order`. The quantum
dimensions `d` are integers for a group double and irrational in general. -/
structure Data where
  p : Val
  n : Nat
  order : Val
  d : Array Val
  s : Array (Array Val)
  t : Array Val
  dual : Array Nat
  /-- Only nonzero multiplicities, as (simple object, multiplicity). -/
  fusion : Array (Array (List (Nat × Nat)))

def sum (p : Val) (indices : List Nat) (f : Nat → Val) : Val :=
  indices.foldl (fun a i => add a (f i)) (scalar p 0)

def cosScale : Nat := 1000000000000000
def piLo : Nat := 3141592653589793
def piHi : Nat := 3141592653589794

/-- Certified lower bound (scaled by `cosScale`) on the alternating Taylor partial sum
`S₁₁(x/cosScale) ≤ cos(x/cosScale)` for `0 ≤ x/cosScale ≤ π/2`. -/
def cosTaylorLoAux (x2Lo x2Hi : Nat) : Nat → Nat → Nat → Nat → Int → Int
  | 0, _, _, _, acc => acc
  | rem + 1, j, tLo, tHi, acc =>
    let d := cosScale * (2 * j + 1) * (2 * j + 2)
    let nextLo := (tLo * x2Lo) / d
    let nextHi := (tHi * x2Hi + d - 1) / d
    let nextAcc := if j % 2 == 0 then acc - (nextHi : Int) else acc + (nextLo : Int)
    cosTaylorLoAux x2Lo x2Hi rem (j + 1) nextLo nextHi nextAcc

/-- Certified upper bound (scaled by `cosScale`) on the alternating Taylor partial sum
`S₁₀(x/cosScale) ≥ cos(x/cosScale)` for `0 ≤ x/cosScale ≤ π/2`. -/
def cosTaylorHiAux (x2Lo x2Hi : Nat) : Nat → Nat → Nat → Nat → Int → Int
  | 0, _, _, _, acc => acc
  | rem + 1, j, tLo, tHi, acc =>
    let d := cosScale * (2 * j + 1) * (2 * j + 2)
    let nextLo := (tLo * x2Lo) / d
    let nextHi := (tHi * x2Hi + d - 1) / d
    let nextAcc := if j % 2 == 0 then acc - (nextLo : Int) else acc + (nextHi : Int)
    cosTaylorHiAux x2Lo x2Hi rem (j + 1) nextLo nextHi nextAcc

def cosTaylorLo (x : Nat) : Int :=
  let x2Lo := (x * x) / cosScale
  let x2Hi := (x * x + cosScale - 1) / cosScale
  cosTaylorLoAux x2Lo x2Hi 11 0 cosScale cosScale (cosScale : Int)

def cosTaylorHi (x : Nat) : Int :=
  let x2Lo := (x * x) / cosScale
  let x2Hi := (x * x + cosScale - 1) / cosScale
  cosTaylorHiAux x2Lo x2Hi 10 0 cosScale cosScale (cosScale : Int)

/-- Certified `[lo, hi]` interval (scaled by `cosScale`) containing `cos(m * π / n)`
for `0 ≤ 2 * m ≤ n` and `n > 0`. -/
def cosQuad (m n : Nat) : Int × Int :=
  if m == 0 then ((cosScale : Int), (cosScale : Int))
  else if 2 * m == n then (0, 0)
  else
    let xLo := (m * piLo) / n
    let xHi := (m * piHi + n - 1) / n
    (cosTaylorLo xHi, cosTaylorHi xLo)

/-- Certified `[lo, hi]` interval (scaled by `cosScale`) containing `cos(2πk / n)` for `n > 0`. -/
def cosInterval (n k : Nat) : Int × Int :=
  let r := k % n
  if 4 * r ≤ n then
    cosQuad (2 * r) n
  else if 4 * r ≤ 2 * n then
    let (lo, hi) := cosQuad (n - 2 * r) n
    (-hi, -lo)
  else if 4 * r ≤ 3 * n then
    let (lo, hi) := cosQuad (2 * r - n) n
    (-hi, -lo)
  else
    cosQuad (2 * n - 2 * r) n

/-- Certified lower bound (scaled by `cosScale`) on `Re(∑ k, a_k ζ_n^k) = ∑ k, a_k cos(2πk / n)`. -/
def realLowerAux (n k : Nat) (acc : Int) : Val → Int
  | [] => acc
  | c :: rest =>
    if c == 0 then realLowerAux n (k + 1) acc rest
    else
      let (lo, hi) := cosInterval n k
      let term := if c > 0 then c * lo else c * hi
      realLowerAux n (k + 1) (acc + term) rest

/-- A strictly positive real cyclotomic element: non-empty basis (`p.length > 0`),
real (`star p n a == a`), and strictly positive either as an integer or via certified
interval arithmetic on `∑ k, a_k cos(2πk / n)`. -/
def positive (p : Val) (n : Nat) (a : Val) : Bool :=
  decide (p.length > 0) &&
    if a == scalar p (a.headD 0) then decide (a.headD 0 > 0)
    else decide (n > 0) && star p n a == a && decide (realLowerAux n 0 0 a > 0)

def Data.valid (a : Data) : Bool :=
  let m := a.d.size
  let p := a.p
  let ids := List.range m
  m > 0 && p.length > 0 && a.n > 0 && a.order.length == p.length && positive p a.n a.order &&
  a.s.size == m && a.t.size == m && a.dual.size == m && a.fusion.size == m &&
  a.t[0]! == scalar p 1 && a.dual[0]! == 0 && a.d[0]! == scalar p 1 &&
  sum p ids (fun i => mul p a.d[i]! a.d[i]!) == mul p a.order a.order &&
  ids.all fun i =>
    a.d[i]!.length == p.length && positive p a.n a.d[i]! && a.dual[i]! < m && a.s[i]!.size == m && a.t[i]!.length == p.length &&
    a.fusion[i]!.size == m && ids.all fun j =>
      let ns := (a.fusion[i]!)[j]!
      (ns.map Prod.fst).eraseDups.length == ns.length &&
      (ns.all fun (k, c) => k < m && c > 0) && (a.s[i]!)[j]!.length == p.length

def weighted (p : Val) (ns : List (Nat × Nat)) (f : Nat → Val) : Val :=
  ns.foldl (fun acc (k, c) => add acc (scale c (f k))) (scalar p 0)

def Data.row (a : Data) (i : Nat) : Bool :=
  let p := a.p
  let ids := List.range a.d.size
  let s := fun j k : Nat => (a.s[j]!)[k]!
  let t := fun j : Nat => a.t[j]!
  let r := a.dual[i]!
  a.dual[r]! == i && t r == t i && a.d[r]! == a.d[i]! &&
  s 0 i == a.d[i]! && power p (t i) a.n == scalar p 1 &&
  ids.all fun j =>
    let n := (a.fusion[i]!)[j]!
    s i j == s j i && s r j == star p a.n (s i j) &&
    sum p ids (fun k => mul p (s i k) (s k j)) ==
      (if j == r then mul p a.order a.order else scalar p 0) &&
    mul p (mul p (t i) (t j)) (sum p ids (fun k => mul p (mul p (s i k) (t k)) (s k j))) ==
      mul p a.order (s i j) &&
    (i != 0 || n == [(j, 1)]) &&
    weighted p n (fun k => a.d[k]!) == mul p a.d[i]! a.d[j]! &&
    ids.all fun l =>
      mul p a.d[l]! (weighted p n (fun k => s k l)) == mul p (s i l) (s j l)

/-- `v` has one entry for each anyon. Only then does `!a.boundary v` say that `v` violates a
Lagrangian condition. -/
def Data.candidate (a : Data) (v : Array Nat) : Bool := v.size == a.d.size

/-- `π` sends every anyon to an anyon. -/
def Data.selfMap (a : Data) (π : Array Nat) : Bool :=
  π.size == a.d.size && π.toList.all (· < a.d.size)

/-- Two nonzero channels in a connected separable algebra must have a
nonzero product. A fusion output must therefore occur in the support. -/
def Data.supportsProducts (a : Data) (v : Array Nat) : Bool :=
  let support := (List.range a.d.size).filter fun i => v[i]! != 0
  support.all fun i => support.all fun j =>
    ((a.fusion[i]!)[j]!).any fun (k, n) => n != 0 && v[k]! != 0

def Data.boundary (a : Data) (v : Array Nat) : Bool :=
  let ids := List.range a.d.size
  v.size == a.d.size && v[0]! == 1 &&
  sum a.p ids (fun i => scale v[i]! a.d[i]!) == a.order &&
  (ids.all fun i =>
    (v[i]! == 0 || a.t[i]! == scalar a.p 1) &&
    sum a.p ids (fun j => scale v[j]! (a.s[i]!)[j]!) == scale v[i]! a.order) &&
  a.supportsProducts v

/-- The permutation `π` of the anyons fixes the vacuum, `s` and `t`. -/
def Data.symmetry (a : Data) (π : Array Nat) : Bool :=
  let m := a.d.size
  let ids := List.range m
  π.size == m && π[0]! == 0 && π.toList.eraseDups.length == m && ids.all fun i =>
    π[i]! < m && a.t[π[i]!]! == a.t[i]! && ids.all fun j => (a.s[π[i]!]!)[π[j]!]! == (a.s[i]!)[j]!

/-- The fusion ring of a boundary with quantum dimensions `d`, and the multiplicities
`branch[i][x]` of the boundary object `x` in the image of the anyon `i`. -/
structure Boundary where
  d : Array Val
  fusion : Array (Array (Array Nat))
  branch : Array (Array Nat)

/-- The boundary is a unital ring with a dimension function of total dimension `order`. -/
def Boundary.ring (b : Boundary) (a : Data) : Bool :=
  let p := a.p
  let r := b.d.size
  let xs := List.range r
  let N := fun x y z : Nat => ((b.fusion[x]!)[y]!)[z]!
  r > 0 && b.fusion.size == r && b.d[0]! == scalar p 1 &&
  sum p xs (fun x => mul p b.d[x]! b.d[x]!) == a.order &&
  xs.all fun x =>
    b.d[x]!.length == p.length && positive p a.n b.d[x]! && b.fusion[x]!.size == r &&
    xs.all fun y =>
      (b.fusion[x]!)[y]!.size == r &&
      N 0 x y == (if x == y then 1 else 0) && N x 0 y == (if x == y then 1 else 0) &&
      sum p xs (fun z => scale (N x y z) b.d[z]!) == mul p b.d[x]! b.d[y]!

def Boundary.associative (b : Boundary) (x : Nat) : Bool :=
  let xs := List.range b.d.size
  let N := fun x y z : Nat => ((b.fusion[x]!)[y]!)[z]!
  xs.all fun y =>
    let xy := (xs.map fun u => (u, N x y u)).filter (·.2 != 0)
    xs.all fun z =>
      let yz := (xs.map fun u => (u, N y z u)).filter (·.2 != 0)
      xs.all fun w =>
        (xy.map fun (u, k) => k * N u z w).sum == (yz.map fun (u, k) => k * N x u w).sum

/-- The branching preserves dimensions, reaches every boundary object, and contains the
vacuum with the multiplicities `v`. -/
def Boundary.branches (b : Boundary) (a : Data) (v : Array Nat) : Bool :=
  let ids := List.range a.d.size
  let xs := List.range b.d.size
  v.size == a.d.size && b.branch.size == a.d.size &&
  (xs.all fun x => ids.any fun i => (b.branch[i]!)[x]! != 0) &&
  (xs.all fun x => (b.branch[0]!)[x]! == if x == 0 then 1 else 0) &&
  ids.all fun i =>
    b.branch[i]!.size == b.d.size && (b.branch[i]!)[0]! == v[i]! &&
    sum a.p xs (fun x => scale (b.branch[i]!)[x]! b.d[x]!) == a.d[i]!

/-- The image of a product with the anyon `i` is the product of the images. -/
def Boundary.multiplicative (b : Boundary) (a : Data) (i : Nat) : Bool :=
  let ids := List.range a.d.size
  let xs := List.range b.d.size
  let image := fun i => (xs.map fun x => (x, (b.branch[i]!)[x]!)).filter (·.2 != 0)
  ids.all fun j =>
    let n := (a.fusion[i]!)[j]!
    xs.all fun z =>
      (n.map fun (k, c) => c * (b.branch[k]!)[z]!).sum ==
        ((image i).flatMap fun (x, k) => (image j).map fun (y, l) =>
          k * l * ((b.fusion[x]!)[y]!)[z]!).sum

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

def χ (g : DoubleTable) (i a t : Nat) := (g.chars[i]!)[a*g.inv.size+t]!

def valid (g : DoubleTable) (d : Data) : Bool :=
  let n := g.inv.size
  let ids := List.range n
  d.order == scalar d.p n && g.prod.size == n*n && g.chars.size == d.d.size &&
  (ids.all fun x =>
    g.inv[x]! < n && g.op x g.inv[x]! == 0 && g.op x 0 == x && g.op 0 x == x &&
    ids.all fun y => g.op x y < n && ids.all fun z =>
      g.op (g.op x y) z == g.op x (g.op y z)) &&
  (List.range d.d.size).all fun i =>
    g.chars[i]!.size == n*n &&
    sum d.p ids (fun a => g.χ i a 0) == d.d[i]! &&
    (ids.all fun a => g.χ i a a == mul d.p d.t[i]! (g.χ i a 0)) &&
    g.pairs.all fun (a,t) => (g.χ i a t).length == d.p.length

def absorbs (g : DoubleTable) (d : Data) (k v : Array Nat) (den : Nat) (psi : Array Nat) : Bool :=
  den > 0 && (den == 1 || psi.size == k.size ^ 2) &&
  k.size > 0 && k[0]! == 0 && k.toList.eraseDups.length == k.size &&
  (k.toList.all fun x => x < g.inv.size && k.toList.all fun y => k.toList.contains (g.op x y)) &&
  d.boundary v && g.pairs.all fun (a,t) =>
    let fixed := (List.range g.inv.size).foldl (fun acc x =>
      let h := k.toList.idxOf (g.conjugate x a)
      let l := k.toList.idxOf (g.conjugate x t)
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
