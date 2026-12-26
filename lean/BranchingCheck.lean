namespace ModularCheck

/-- Compare all specified object images in one injective numbering of the
boundary simples. The first label is the tensor unit. A column missing from
the realization must have multiplicity zero in every specified row. -/
def Boundary.realizes (b : Boundary) (labels : List Nat)
    (images : List (Nat × Array Nat)) : Bool :=
  labels.head? == some 0 && labels.eraseDups.length == labels.length &&
  (labels.all fun x => x < b.d.size) && !images.isEmpty &&
  images.all fun (a, counts) =>
    a < b.branch.size && counts.size == labels.length &&
    b.branch[a]!.size == b.d.size &&
    (List.range b.d.size).all fun x =>
      let j := labels.idxOf x
      (b.branch[a]!)[x]! == if j < counts.size then counts[j]! else 0

/-- The electric boundary forgets the charge. The vacuum holonomy gives
the dimension of each flux fiber, and the fluxes fuse by the group law. -/
def Boundary.electric (b : Boundary) (d : Data) (g : DoubleTable) : Bool :=
  let ids := List.range g.inv.size
  b.d.size == g.inv.size &&
  (ids.all fun x =>
    b.d[x]! == scalar d.p 1 &&
    ids.all fun y => ids.all fun z =>
      ((b.fusion[x]!)[y]!)[z]! == if g.op x y == z then 1 else 0) &&
  (List.range d.d.size).all fun a =>
    ids.all fun x => g.χ a x 0 == scalar d.p (b.branch[a]!)[x]!

end ModularCheck
