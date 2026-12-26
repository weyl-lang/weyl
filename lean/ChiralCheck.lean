
namespace ModularCheck

/-- Multiplicity-free fusion channels with both braidings supplied by the input. -/
structure Chiral where
  dims : Array Val
  twists : Array Val
  /-- Dual label, common denominator and numerator of the vacuum zigzag F entry. -/
  zigzag : Array (Nat × Nat × Val)
  channels : Array (Array (List (Nat × Val × Val)))

namespace Chiral

def link (c : Chiral) (p : Val) (a b : Nat) :=
  (c.channels[a]!)[b]!.foldl (fun s (k,r,t) =>
    add s (mul p (mul p r t) c.dims[k]!)) (scalar p 0)

/-- The balancing equations alone allow multiple choices of twist. Fix that
ambiguity by the spherical trace prescription θₐ R^{a,a*}_1 = dₐ F^{a,a*,a}_a[1,1]. -/
def vacuum (c : Chiral) (p : Val) (a : Nat) : Bool :=
  let (b,den,f) := c.zigzag[a]!
  b < c.dims.size && 0 < den && f.length == p.length &&
  ((c.channels[a]!)[b]!.any fun (k,r,_) =>
    k == 0 && scale den (mul p c.twists[a]! r) == mul p c.dims[a]! f)

def valid (c : Chiral) (d : Data) : Bool :=
  let n := c.dims.size
  let ids := List.range n
  let p := d.p
  0 < n && d.d.size == n*n && c.twists.size == n && c.zigzag.size == n && c.channels.size == n &&
  d.order == sum p ids (fun a => mul p c.dims[a]! c.dims[a]!) &&
  ids.all fun a =>
    c.channels[a]!.size == n && c.dims[a]!.length == p.length &&
    c.twists[a]!.length == p.length && c.vacuum p a &&
    ids.all fun b =>
      let terms := (c.channels[a]!)[b]!
      mul p c.dims[a]! c.dims[b]! ==
        terms.foldl (fun s (k,_,_) => add s c.dims[k]!) (scalar p 0) &&
      terms.all fun (k,r,t) =>
        k < n && r.length == p.length && t.length == p.length &&
        mul p (mul p r t) (mul p c.twists[a]! c.twists[b]!) == c.twists[k]!

/-- Recover all rows of the product with the reverse category from the balancing
data, taking the trace of the double braiding separately in each factor. -/
def productRow (c : Chiral) (d : Data) (i : Nat) : Bool :=
  let p := d.p
  let n := c.dims.size
  let a := i / n
  let b := i % n
  d.d[i]! == mul p c.dims[a]! c.dims[b]! &&
  d.t[i]! == mul p c.twists[a]! (star p d.n c.twists[b]!) &&
  (List.range d.d.size).all fun j =>
    (d.s[i]!)[j]! == mul p (c.link p a (j / n)) (star p d.n (c.link p b (j % n)))

end Chiral
end ModularCheck

/-- In the diagonal condensation, the boundary simple labels are those of
the chiral input itself. Compare every branching coefficient with the
actual channel list of a ⊗ b*, including the vacuum multiplicity. -/
def ModularCheck.Chiral.diagonal (c : ModularCheck.Chiral) (b : ModularCheck.Boundary)
    (v : Array Nat) : Bool :=
  let r := c.dims.size
  let ids := List.range r
  b.d == c.dims && v.size == r*r && ids.all fun a =>
    ids.all fun y =>
      let i := a*r+y
      let dual := c.zigzag[y]!.1
      v[i]! == (if a == y then 1 else 0) &&
      b.branch[i]! == (b.fusion[a]!)[dual]! && ids.all fun x =>
        ((b.fusion[a]!)[y]!)[x]! == ((c.channels[a]!)[y]!.map Prod.fst).count x
