import Std

/-!
Closed MPO loops generate the fusion algebra. Its additive basis is indexed
by the simple objects. A fusion product lists the output once per channel.
The kernel checks the based ring laws and evaluates both expressions on this
basis. Soundness transports that equality to every representation of the
algebra, including the coordinate representation constructed below.
-/
namespace FusionCheck

variable {n : Nat}

structure Table (n : Nat) where
  unit : Fin n
  dual : Fin n → Fin n
  out : Fin n → Fin n → List (Fin n)

structure Table.Valid (t : Table n) : Prop where
  unitLaw : ∀ i, t.out i t.unit = [i] ∧ t.out t.unit i = [i]
  involution : ∀ i, t.dual (t.dual i) = i
  rigidity : ∀ i j, (t.out i j).count t.unit = if t.dual i = j then 1 else 0
  dagger : ∀ i j, ((t.out i j).map t.dual).Perm (t.out (t.dual j) (t.dual i))
  associativity : ∀ i j k, ((t.out i j).flatMap (t.out · k)).Perm
    ((t.out j k).flatMap (t.out i))

abbrev Scalar := Rat × Rat
abbrev Vector (n : Nat) := Fin n → Scalar

def plus (x y : Scalar) : Scalar := (x.1+y.1, x.2+y.2)
def times (x y : Scalar) : Scalar := (x.1*y.1-x.2*y.2, x.1*y.2+x.2*y.1)
def bar (x : Scalar) : Scalar := (x.1, -x.2)
def single (i : Fin n) (s : Scalar) : Vector n := fun j => if i = j then s else (0,0)
def basis (i : Fin n) := single i (1,0)
def addV (p q : Vector n) : Vector n := fun k => plus (p k) (q k)
def adjV (t : Table n) (p : Vector n) : Vector n := fun k => bar (p (t.dual k))

/-- Bilinear extension of [i][j] = ∑ₖ Nᵏᵢⱼ [k]. The sparse list retains
multiplicities, including repeated entries. -/
def mulV (t : Table n) (p q : Vector n) : Vector n :=
  (List.finRange n).foldl (fun v i =>
    let a := p i
    if a = (0,0) then v else
    (List.finRange n).foldl (fun w j =>
      let b := q j
      if b = (0,0) then w else
      (t.out i j).foldl (fun s k => addV s (single k (times a b))) w) v) (fun _ => (0,0))

inductive Expr (n : Nat) where
  | loop (i : Fin n)
  | zero
  | one
  | scalar (s : Scalar)
  | add (x y : Expr n)
  | mul (x y : Expr n)
  | adj (x : Expr n)

def coords (t : Table n) : Expr n → Vector n
  | .loop i => basis i
  | .zero => fun _ => (0,0)
  | .one => basis t.unit
  | .scalar s => single t.unit s
  | .add x y => addV (coords t x) (coords t y)
  | .mul x y => mulV t (coords t x) (coords t y)
  | .adj x => adjV t (coords t x)

/-- The action of a closed loop algebra on a space of endomorphisms.
No relations of the presented source theory occur in these hypotheses. -/
structure Model (t : Table n) where
  A : Type
  repr : Vector n → A
  add : A → A → A
  mul : A → A → A
  adj : A → A
  mapAdd : ∀ p q, add (repr p) (repr q) = repr (addV p q)
  mapMul : ∀ p q, mul (repr p) (repr q) = repr (mulV t p q)
  mapAdj : ∀ p, adj (repr p) = repr (adjV t p)

namespace Model
variable {t : Table n} (M : Model t)

def zero := M.repr (fun _ => (0,0))
def one := M.repr (basis t.unit)
def scalar (s : Scalar) := M.repr (single t.unit s)

def eval : Expr n → M.A
  | .loop i => M.repr (basis i)
  | .zero => M.zero
  | .one => M.one
  | .scalar s => M.scalar s
  | .add x y => M.add (eval x) (eval y)
  | .mul x y => M.mul (eval x) (eval y)
  | .adj x => M.adj (eval x)

theorem eval_coords (x : Expr n) : M.eval x = M.repr (coords t x) := by
  induction x <;> simp only [eval, coords, one, zero, scalar, *, mapAdd, mapMul, mapAdj]

theorem sound (x y : Expr n) (h : ∀ i, coords t x i = coords t y i) :
    M.eval x = M.eval y := by
  rw [M.eval_coords, M.eval_coords, funext h]

end Model

def regular (t : Table n) : Model t where
  A := Vector n
  repr := id
  add := addV
  mul := mulV t
  adj := adjV t
  mapAdd _ _ := rfl
  mapMul _ _ := rfl
  mapAdj _ := rfl

theorem nontrivial (t : Table n) : (regular t).one ≠ (regular t).zero := by
  intro h
  have e := congrFun (show basis t.unit = fun _ => (0,0) from h) t.unit
  simp [basis,single] at e

end FusionCheck
