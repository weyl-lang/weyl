import Std

namespace WeylLib.MetricGroup

variable (phases : Array (Nat × Nat)) (product : Array (Array Nat))

private def den := phases.foldl (fun d t => Nat.lcm d t.2) 1
private def spin (a : Nat) := phases[a]!.1 * (den phases / phases[a]!.2)
private def op (a b : Nat) := (product[a]!)[b]!
private def braid (a b : Nat) :=
  (spin phases (op product a b) + 2 * den phases - spin phases a - spin phases b) % den phases

/-- A finite abelian group with a nondegenerate quadratic form. -/
def metric : Bool :=
  let ids := List.range phases.size
  let d := den phases
  let q := spin phases
  let mul := op product
  let b := braid phases product
  phases.size > 0 && product.size == phases.size &&
  product.all (fun row => row.size == phases.size) && d > 0 && q 0 == 0 &&
  ids.all fun x =>
    q x < d && mul 0 x == x &&
    (ids.any fun y => mul x y == 0 && q x == q y) &&
    (x == 0 || ids.any fun y => b x y != 0) &&
    ids.all fun y =>
      mul x y < phases.size && mul x y == mul y x &&
      ids.all fun z =>
        mul (mul x y) z == mul x (mul y z) &&
        b x (mul y z) == (b x y + b x z) % d

/-- A bosonic subgroup equal to its orthogonal complement in the metric group. -/
def lagrangian (labels : List Nat) : Bool :=
  labels.contains 0 && labels.eraseDups.length == labels.length &&
  labels.length ^ 2 == phases.size &&
  (labels.all fun a => a < phases.size && spin phases a == 0 &&
    labels.all fun b => labels.contains (op product a b)) &&
  (List.range phases.size).all fun i =>
    labels.contains i == labels.all (fun a => braid phases product a i == 0)

theorem lagrangian_size {labels : List Nat} (h : lagrangian phases product labels = true) :
    labels.length ^ 2 = phases.size := by
  simp only [lagrangian, Bool.and_eq_true, beq_iff_eq] at h
  exact h.1.1.2

end WeylLib.MetricGroup
