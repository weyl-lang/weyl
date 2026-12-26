import Std

/-!
Kernel computation of the defining relations of a Core operator presentation.
The target basis consists of X^x Z^z words with Gaussian rational coefficients.
Three disjoint sets of bits represent spin, Majorana and CAR tensor factors.
Within each odd factor the lower modes contribute Jordan–Wigner Z strings.
-/
namespace RealizeCheck

structure Term where
  x : Nat
  z : Nat
  re : Rat
  im : Rat
  deriving BEq, ReflBEq, LawfulBEq

abbrev Poly := List Term

def scalar (r i : Rat) : Poly := [⟨0, 0, r, i⟩]
def one := scalar 1 0

def sign (z x : Nat) : Rat :=
  let m := z &&& x
  (List.range (m.log2 + 1)).foldl (fun s j => if m.testBit j then -s else s) 1

attribute [local instance] lexOrd
abbrev Coefficients := Std.TreeMap (Nat × Nat) (Rat × Rat)

/-- Collect equal Pauli words as they occur. Dropping zero coefficients
    keeps the support small when multiplying sums with cancellations. -/
def accumulate (m : Coefficients) (t : Term) : Coefficients :=
  m.alter (t.x, t.z) fun old =>
    let (r, i) := old.getD (0, 0)
    let v := (r + t.re, i + t.im)
    if v == (0, 0) then none else some v

def word (a b : Term) : Term :=
  let s := sign a.z b.x
  ⟨a.x ^^^ b.x, a.z ^^^ b.z,
    s * (a.re * b.re - a.im * b.im), s * (a.re * b.im + a.im * b.re)⟩

def mul (p q : Poly) : Poly :=
  let m := p.foldl (init := (∅ : Coefficients)) fun m a => q.foldl (init := m) fun m b =>
    accumulate m (word a b)
  m.toList.map fun ((x, z), (r, i)) => ⟨x, z, r, i⟩

def adj (p : Poly) : Poly :=
  p.map fun a => ⟨a.x, a.z, sign a.z a.x * a.re, -sign a.z a.x * a.im⟩

def equal (p q : Poly) : Bool :=
  (p.foldl accumulate ∅).toList == (q.foldl accumulate ∅).toList

inductive Kind where
  | x | y | z | majorana | destroy | create
  deriving BEq

def bit (factor mode : Nat) := 2 ^ (3 * mode + factor)

def lower (factor mode : Nat) :=
  (List.range mode).foldl (fun mask j => mask + bit factor j) 0

def op (k : Kind) (i : Nat) : Poly :=
  match k with
  | .x => [⟨bit 0 i, 0, 1, 0⟩]
  | .y => [⟨bit 0 i, bit 0 i, 0, 1⟩]
  | .z => [⟨0, bit 0 i, 1, 0⟩]
  | .majorana => [⟨bit 1 i, lower 1 i, 1, 0⟩]
  | .destroy | .create =>
    let x := bit 2 i
    let z := lower 2 i
    [⟨x, z, 1/2, 0⟩, ⟨x, z + x, if k == .create then 1/2 else -1/2, 0⟩]


/-!
Keep strings of Clifford rotations factored. A form denotes
`head · (1 + p₁) · … · (1 + pₖ)`, with the projector and any other
non-invertible factors in the leading polynomial. A candidate gate
is a binomial with p² = −1. Both the exchange of a monomial across a
gate and the cancellation of adjacent inverse gates are checked locally
using exact word products. This avoids enumerating subsets of the gates.
-/
structure Form where
  head : Poly
  gates : List Term := []

def promote (a : Form) : Form :=
  match a.head with
  | [u, p] =>
    if u == ⟨0,0,1,0⟩ && word p p == ⟨0,0,-1,0⟩ then ⟨one, p :: a.gates⟩
    else a
  | _ => a

/-- (1+p) q = r (1+p). Match q and p q with r and r p, in either order. -/
def through (p q : Term) : Option Term :=
  let r := word p q
  if r == word q p then some q
  else if word r p == q then some r
  else none

def shift (gs : List Term) (h : Poly) : Option Poly :=
  gs.foldrM (fun p terms => terms.mapM (through p)) h

/-- Prepend one gate to the remaining gate string. If p+q = 0 and pq = 1,
    the two adjacent factors contribute exactly 2 times the identity. -/
def prepend (p : Term) (a : Form) : Form :=
  match a.gates with
  | q :: rest =>
    if p == ⟨q.x,q.z,-q.re,-q.im⟩ && equal (mul (one ++ [p]) (one ++ [q])) (one ++ one) then
      ⟨mul (one ++ one) a.head, rest⟩
    else ⟨a.head, p :: a.gates⟩
  | [] => ⟨a.head,[p]⟩

def times (limit : Nat) (a b : Form) : Option Form := do
  let l := promote a
  let r := promote b
  guard (l.head.length * r.head.length ≤ limit)
  let h ← shift l.gates r.head
  return l.gates.foldr prepend ⟨mul l.head h, r.gates⟩

def dagger (a : Form) : Option Form := do
  let gs := adj a.gates.reverse
  return ⟨← shift gs (adj a.head), gs⟩

def plus (limit : Nat) (a b : Form) : Option Form := do
  guard (a.gates == b.gates && a.head.length + b.head.length ≤ limit)
  return ⟨a.head ++ b.head, a.gates⟩

inductive Expr where
  | leaf (v : Poly)
  | sum (l r : Expr)
  | prod (l r : Expr)
  | star (a : Expr)

def Expr.expand : Expr → Poly
  | .leaf v => v
  | .sum a b => a.expand ++ b.expand
  | .prod a b => mul a.expand b.expand
  | .star a => adj a.expand

def Expr.factor (limit : Nat) : Expr → Option Form
  | .leaf v => some ⟨v,[]⟩
  | .sum a b => do plus limit (← a.factor limit) (← b.factor limit)
  | .prod a b => do times limit (← a.factor limit) (← b.factor limit)
  | .star a => do dagger (← a.factor limit)

/-- Count words before collection. The lower bound of one also budgets products
    that are later annihilated by a zero factor. -/
def Expr.sizeBound : Expr → Nat
  | .leaf v => max 1 v.length
  | .sum a b => a.sizeBound + b.sizeBound
  | .prod a b => a.sizeBound * b.sizeBound
  | .star a => a.sizeBound

def same (limit : Nat) (a b : Expr) : Bool :=
  if a.sizeBound ≤ limit && b.sizeBound ≤ limit then equal a.expand b.expand else
  match a.factor limit, b.factor limit with
  | some l, some r =>
    (l.gates == r.gates && equal l.head r.head) || (equal l.head [] && equal r.head [])
  | _, _ => false

structure Image where
  kind : Kind
  mode : Nat
  val : Expr

def car (a : Image) := a.kind == .destroy || a.kind == .create
def annihilator (a : Image) := if a.kind == .create then Expr.star a.val else a.val

def anti (a b : Expr) : Expr := .sum (.prod a b) (.prod b a)

abbrev Equation := Expr × Expr

def unary (a : Image) : List Equation :=
  if car a then
    [(.prod a.val a.val, .leaf []), (anti a.val (.star a.val), .leaf one)]
  else [(.star a.val, a.val), (.prod a.val a.val, .leaf one)]

def pair (xs : List Image) (a b : Image) : List Equation :=
  let p := a.val
  let q := b.val
  if car a && car b then
    let u := annihilator a
    let v := annihilator b
    if a.mode == b.mode then [(u, v)]
    else [(anti u v, .leaf []), (anti u (.star v), .leaf [])]
  else if a.kind == .majorana && b.kind == .majorana then
    if a.mode == b.mode then [(p, q)] else [(anti p q, .leaf [])]
  else if car a || car b || a.kind == .majorana || b.kind == .majorana || a.mode != b.mode then
    [(.prod p q, .prod q p)]
  else if a.kind == b.kind then [(p, q)]
  else
    -- Anticommutation alone would accept an orientation-reversing axis permutation.
    (anti p q, .leaf []) ::
      (if a.kind == .x && b.kind == .y then xs.filterMap fun c =>
        if c.kind == .z && c.mode == a.mode then
          some (.prod p q, .prod (.leaf (scalar 0 1)) c.val)
        else none
       else [])

def equations (xs : List Image) : List Equation :=
  xs.flatMap fun a => unary a ++ xs.flatMap (pair xs a)

def preserves (limit : Nat) (xs : List Image) : Bool :=
  (equations xs).all fun e => same limit e.1 e.2

/-- An interpretation of the finite Pauli polynomial calculus. No laws
    about circuits, their factorizations or source relations are assumed. -/
structure Model where
  A : Type
  add : A → A → A
  mul : A → A → A
  adj : A → A
  poly : Poly → A
  assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  addComm : ∀ a b, add a b = add b a
  mulAdd : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  addMul : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  oneMul : ∀ a, mul (poly one) a = a
  mulOne : ∀ a, mul a (poly one) = a
  zeroMul : ∀ a, mul (poly []) a = poly []
  mulZero : ∀ a, mul a (poly []) = poly []
  adjMul : ∀ a b, adj (mul a b) = mul (adj b) (adj a)
  polyAdd : ∀ a b, poly (a ++ b) = add (poly a) (poly b)
  polyMul : ∀ a b, poly (RealizeCheck.mul a b) = mul (poly a) (poly b)
  polyAdj : ∀ a, poly (RealizeCheck.adj a) = adj (poly a)
  polyWord : ∀ a b, poly [word a b] = mul (poly [a]) (poly [b])
  collect : ∀ {a b}, equal a b = true → poly a = poly b

namespace Model
variable (M : Model)

def eval : Expr → M.A
  | .leaf v => M.poly v
  | .sum a b => M.add (eval a) (eval b)
  | .prod a b => M.mul (eval a) (eval b)
  | .star a => M.adj (eval a)

theorem expand_eq (a : Expr) : M.poly a.expand = M.eval a := by
  induction a <;> simp_all only [Expr.expand, eval, M.polyMul, M.polyAdd, M.polyAdj]

def gate (p : Term) := M.poly (one ++ [p])

def chain : List Term → M.A
  | [] => M.poly one
  | p :: gs => M.mul (M.gate p) (chain gs)

def denote (a : Form) := M.mul (M.poly a.head) (M.chain a.gates)

theorem through_eq {p q r : Term} (h : through p q = some r) :
    M.mul (M.gate p) (M.poly [q]) = M.mul (M.poly [r]) (M.gate p) := by
  rw [gate, M.polyAdd, M.addMul, M.mulAdd, M.oneMul, M.mulOne, ← M.polyWord, ← M.polyWord]
  unfold through at h
  dsimp only at h
  split at h
  · rename_i he
    have := beq_iff_eq.mp he
    cases h
    rw [this]
  · split at h
    · rename_i he
      have := beq_iff_eq.mp he
      cases h
      rw [this, M.addComm]
    · contradiction

theorem shift_one {p : Term} {x y : Poly} (h : x.mapM (through p) = some y) :
    M.mul (M.gate p) (M.poly x) = M.mul (M.poly y) (M.gate p) := by
  induction x generalizing y with
  | nil =>
    cases h
    change M.mul (M.gate p) (M.poly []) = M.mul (M.poly []) (M.gate p)
    rw [M.mulZero, M.zeroMul]
  | cons q qs ih =>
    simp only [List.mapM_cons, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨r, hr, rs, hrs, rfl⟩ := h
    change M.mul (M.gate p) (M.poly ([q] ++ qs)) =
      M.mul (M.poly ([r] ++ rs)) (M.gate p)
    rw [M.polyAdd, M.polyAdd, M.mulAdd, M.addMul, M.through_eq hr, ih hrs]

theorem shift_eq {gs : List Term} {x y : Poly} (h : shift gs x = some y) :
    M.mul (M.chain gs) (M.poly x) = M.mul (M.poly y) (M.chain gs) := by
  induction gs generalizing y with
  | nil =>
    cases h
    rw [chain, M.oneMul, M.mulOne]
  | cons p ps ih =>
    simp only [shift, List.foldrM_cons, bind, Option.bind_eq_some_iff] at h
    obtain ⟨z, hz, hy⟩ := h
    rw [chain, M.assoc, ih hz, ← M.assoc, M.shift_one hy, M.assoc]

theorem promote_eq (x : Form) : M.denote (promote x) = M.denote x := by
  unfold promote
  split
  · rename_i u p hx
    split
    · rename_i h
      have hu := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h).1
      simp only [denote, chain, M.oneMul, gate, hx, hu]
      rfl
    · rfl
  · rfl

def withPrefix (b : M.A) (a : Form) :=
  M.mul (M.poly a.head) (M.mul b (M.chain a.gates))

theorem prepend_eq (p : Term) (a : Form) (b : M.A) :
    M.withPrefix b (prepend p a) = M.withPrefix (M.mul b (M.gate p)) a := by
  unfold prepend
  split
  · rename_i q qs hg
    split
    · rename_i h
      have h₂ := M.collect ((Bool.and_eq_true _ _).mp h).2
      rw [M.polyMul] at h₂
      change M.mul (M.gate p) (M.gate q) = _ at h₂
      simp only [withPrefix, hg, M.polyMul, chain]
      rw [M.assoc b, ← M.assoc (M.gate p), h₂, M.polyAdd, M.addMul, M.oneMul, M.addMul,
        M.addMul, M.oneMul, M.mulAdd, M.mulAdd]
    · simp only [withPrefix, hg, chain, M.assoc]
  · rename_i hg
    simp only [withPrefix, hg, chain, M.assoc]

theorem fold_eq (gs : List Term) (a : Form) (b : M.A) :
    M.withPrefix b (gs.foldr prepend a) = M.withPrefix (M.mul b (M.chain gs)) a := by
  induction gs generalizing b with
  | nil => simp only [chain, M.mulOne, List.foldr_nil]
  | cons p ps ih => rw [List.foldr_cons, M.prepend_eq, ih, chain, M.assoc]

theorem times_eq {limit : Nat} {a b c : Form} (h : times limit a b = some c) :
    M.denote c = M.mul (M.denote a) (M.denote b) := by
  simp only [times, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
  obtain ⟨_, _, x, hx, rfl⟩ := h
  rw [← M.promote_eq a, ← M.promote_eq b]
  have hf := M.fold_eq (promote a).gates
    ⟨RealizeCheck.mul (promote a).head x, (promote b).gates⟩ (M.poly one)
  simp only [withPrefix, M.oneMul] at hf
  unfold denote
  rw [hf, M.polyMul, M.assoc, M.assoc,
      ← M.assoc (M.chain _), M.shift_eq hx, M.assoc]

theorem chainAppend (gs hs : List Term) :
    M.chain (gs ++ hs) = M.mul (M.chain gs) (M.chain hs) := by
  induction gs with
  | nil => simp only [chain, List.nil_append, M.oneMul]
  | cons p ps ih => simp only [List.cons_append, chain, M.assoc, ih]

theorem chainAdj (gs : List Term) :
    M.chain (RealizeCheck.adj gs.reverse) = M.adj (M.chain gs) := by
  have adjOne : RealizeCheck.adj one = one := beq_iff_eq.mp (by decide +kernel)
  induction gs with
  | nil =>
    change M.poly one = M.adj (M.poly one)
    rw [← M.polyAdj, adjOne]
  | cons p ps ih =>
    rw [chain, M.adjMul, List.reverse_cons, RealizeCheck.adj, List.map_append,
        M.chainAppend]
    unfold RealizeCheck.adj at ih
    rw [ih, List.map_singleton, chain, chain, M.mulOne, gate, gate, ← M.polyAdj]
    unfold RealizeCheck.adj at adjOne ⊢
    rw [List.map_append, adjOne, List.map_singleton]

theorem dagger_eq {a b : Form} (h : dagger a = some b) :
    M.denote b = M.adj (M.denote a) := by
  simp only [dagger, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
  obtain ⟨x, hx, rfl⟩ := h
  simp only [denote]
  rw [← M.shift_eq hx, M.chainAdj, M.polyAdj, M.adjMul]

theorem plus_eq {limit : Nat} {a b c : Form} (h : plus limit a b = some c) :
    M.denote c = M.add (M.denote a) (M.denote b) := by
  have hg : a.gates = b.gates := by
    by_cases hbad : a.gates = b.gates
    · exact hbad
    simp [plus, hbad, guard] at h <;> contradiction
  simp only [plus, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
  obtain ⟨_, _, rfl⟩ := h
  simp only [denote, M.polyAdd, hg, M.addMul]

theorem factor_eq {k : Nat} {a : Expr} {f : Form} (h : a.factor k = some f) :
    M.denote f = M.eval a := by
  induction a generalizing f with
  | leaf v =>
    cases h
    simp only [denote, chain, M.mulOne, eval]
  | sum a b iha ihb =>
    simp only [Expr.factor, bind, Option.bind_eq_some_iff] at h
    obtain ⟨x, hx, y, hy, h⟩ := h
    rw [M.plus_eq h, iha hx, ihb hy, eval]
  | prod a b iha ihb =>
    simp only [Expr.factor, bind, Option.bind_eq_some_iff] at h
    obtain ⟨x, hx, y, hy, h⟩ := h
    rw [M.times_eq h, iha hx, ihb hy, eval]
  | star a ih =>
    simp only [Expr.factor, bind, Option.bind_eq_some_iff] at h
    obtain ⟨x, hx, h⟩ := h
    rw [M.dagger_eq h, ih hx, eval]

/-- Equality checked using factored rotations is valid in every model
    of the same finite polynomial calculus as direct expansion. -/
theorem sound {k : Nat} {a b : Expr} (h : same k a b = true) : M.eval a = M.eval b := by
  unfold same at h
  split at h
  · rw [← M.expand_eq, ← M.expand_eq b, M.collect h]
  · split at h
    · rename_i l r hl hr
      rw [← M.factor_eq hl, ← M.factor_eq hr, denote, denote]
      simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
      rcases h with ⟨hg, hp⟩ | ⟨hx, hy⟩
      · rw [hg, M.collect hp]
      · rw [M.collect hx, M.collect hy, M.zeroMul, M.zeroMul]
    · contradiction

def realizes (xs : List Image) : Prop :=
  ∀ e ∈ equations xs, M.eval e.1 = M.eval e.2

theorem preserves_sound {limit : Nat} {xs : List Image} (h : preserves limit xs = true) :
    M.realizes xs := fun e he => M.sound ((List.all_eq_true.mp h) e he)

end Model
end RealizeCheck

/-!
A concrete interpretation on the computational basis. A basis state is
encoded by its finite set of occupied bits (a natural number), with
Gaussian rational amplitudes. For a test function f on basis vectors
the forward pullback of X^x Z^z evaluates f at n xor x and multiplies by
(-1)^(z·n). The adjoint pullback reverses the shift before computing the
sign and conjugates the coefficient.

The map used to collect coefficients is an implementation detail. The
proof below reduces it to summing the individual word actions, including
the case where a coefficient becomes zero and disappears from the map.
-/
namespace RealizeCheck.Basis

/-- Parity of the first n bits. -/
def parity (m n : Nat) : Rat :=
  (List.range n).foldl (fun s j => if m.testBit j then -s else s) 1

theorem parity_succ (m n : Nat) :
    parity m (n+1) = if m.testBit n then -parity m n else parity m n := by
  simp only [parity, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem parity_xor (m n k : Nat) : parity (m ^^^ n) k = parity m k * parity n k := by
  induction k with
  | zero => change (1 : Rat) = 1 * 1; grind
  | succ k ih =>
    rw [parity_succ, parity_succ m, parity_succ n, ih, Nat.testBit_xor]
    cases m.testBit k <;> cases n.testBit k <;> simp <;> grind

theorem parity_stable (m n : Nat) (h : m.log2 + 1 ≤ n) :
    parity m n = parity m (m.log2 + 1) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  clear h
  induction k with
  | zero => rfl
  | succ k ih =>
    have ht : m < 2^(m.log2 + 1 + k) := by
      by_cases hn : m = 0
      · subst m; exact Nat.two_pow_pos _
      · exact (Nat.log2_lt hn).mp (by omega)
    rw [Nat.add_succ, parity_succ, Nat.testBit_lt_two_pow ht, ih]
    rfl

theorem parity_all (m n : Nat) :
    parity (m ^^^ n) ((m ^^^ n).log2 + 1) =
    parity m (m.log2 + 1) * parity n (n.log2 + 1) := by
  let k := m.log2 + n.log2 + (m ^^^ n).log2 + 1
  have h := parity_xor m n k
  rwa [parity_stable _ k (by unfold k; omega),
       parity_stable m k (by unfold k; omega), parity_stable n k (by unfold k; omega)] at h

theorem sign_x (z x y : Nat) : sign z (x ^^^ y) = sign z x * sign z y := by
  unfold sign
  rw [Nat.and_xor_distrib_left]
  exact parity_all _ _

theorem sign_z (z w x : Nat) : sign (z ^^^ w) x = sign z x * sign w x := by
  unfold sign
  rw [Nat.and_xor_distrib_right]
  exact parity_all _ _

theorem sign_sq (z x : Nat) : sign z x * sign z x = 1 := by
  rw [← sign_x, Nat.xor_self, sign, Nat.and_zero]
  rfl

theorem sign_zero (n : Nat) : sign 0 n = 1 := by rw [sign, Nat.zero_and]; rfl

abbrev C := Rat × Rat
abbrev Ket := Nat → C

def add (u v : Ket) : Ket := fun n => ((u n).1 + (v n).1, (u n).2 + (v n).2)
def zero : Ket := fun _ => (0, 0)

@[ext] structure Linear where
  run : Ket → Ket
  map_add : ∀ u v, run (add u v) = add (run u) (run v)
  map_zero : run zero = zero

theorem add_assoc (a b c : Ket) : add (add a b) c = add a (add b c) := by
  funext n; apply Prod.ext <;> simp only [add] <;> grind

theorem add_comm (a b : Ket) : add a b = add b a := by
  funext n; apply Prod.ext <;> simp only [add] <;> grind

theorem add_zero (a : Ket) : add a zero = a := by
  funext n; apply Prod.ext <;> simp only [add,zero] <;> grind

def Linear.plus (a b : Linear) : Linear where
  run v := add (a.run v) (b.run v)
  map_add u v := by
    rw [a.map_add,b.map_add]
    funext n; apply Prod.ext <;> simp only [add] <;> grind
  map_zero := by rw [a.map_zero,b.map_zero,add_zero]

def Linear.comp (a b : Linear) : Linear where
  run v := a.run (b.run v)
  map_add u v := by rw [b.map_add,a.map_add]
  map_zero := by rw [b.map_zero,a.map_zero]

def Linear.id : Linear := ⟨fun v => v, fun _ _ => rfl, rfl⟩
def Linear.null : Linear := ⟨fun _ => zero, fun _ _ => (add_zero _).symm, rfl⟩

/-- Forward and adjoint actions on each computational basis vector,
    pulled back to functions on basis labels. -/
@[ext] structure Operator where
  f : Linear
  b : Linear

def plus (a b : Operator) : Operator := ⟨a.f.plus b.f, a.b.plus b.b⟩
def prod (a b : Operator) : Operator := ⟨b.f.comp a.f, a.b.comp b.b⟩
def star (a : Operator) : Operator := ⟨a.b,a.f⟩
def null : Operator := ⟨Linear.null, Linear.null⟩
def unit : Operator := ⟨Linear.id, Linear.id⟩

def act (x : Nat) (c : Nat → C) : Linear where
  run v n := let (r,i) := c n
             let (a,b) := v (n ^^^ x)
             (r*a - i*b, r*b + i*a)
  map_add u v := by funext n; apply Prod.ext <;> simp only [add] <;> grind
  map_zero := by funext n; simp only [zero] <;> grind

def atom (t : Term) : Operator :=
  ⟨act t.x (fun n => (sign t.z n * t.re, sign t.z n * t.im)),
   act t.x (fun n => (sign t.z (n ^^^ t.x) * t.re, -sign t.z (n ^^^ t.x) * t.im))⟩

theorem atom_prod (a b : Term) : atom (word a b) = prod (atom a) (atom b) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v n <;> apply Prod.ext <;>
    simp only [atom, prod, Linear.comp, act, word, Nat.xor_assoc, sign_z, sign_x] <;>
    (try rw [Nat.xor_comm b.x a.x]) <;>
    have h := sign_sq a.z b.x <;> grind

theorem atom_star (a : Term) :
    atom ⟨a.x,a.z,sign a.z a.x * a.re,-sign a.z a.x * a.im⟩ = star (atom a) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v n <;> apply Prod.ext <;>
    simp only [atom, star, act, sign_x] <;> have h := sign_sq a.z a.x <;> grind

theorem atom_one : atom ⟨0,0,1,0⟩ = unit := by
  apply Operator.ext <;> apply Linear.ext <;> funext v n <;> apply Prod.ext <;>
    simp only [atom, unit, Linear.id, act, sign_zero, Nat.xor_zero] <;> grind

theorem atom_add (x z : Nat) (a b c d : Rat) :
    atom ⟨x,z,a+c,b+d⟩ = plus (atom ⟨x,z,a,b⟩) (atom ⟨x,z,c,d⟩) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v n <;> apply Prod.ext <;>
    simp only [atom, plus, Linear.plus, act, add] <;> grind

theorem atom_zero (x z : Nat) : atom ⟨x,z,0,0⟩ = null := by
  apply Operator.ext <;> apply Linear.ext <;> funext v n <;> apply Prod.ext <;>
    simp only [atom, null, Linear.null, act, zero] <;> grind

theorem plus_assoc (a b c : Operator) : plus (plus a b) c = plus a (plus b c) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v <;> exact add_assoc _ _ _

theorem plus_comm (a b : Operator) : plus a b = plus b a := by
  apply Operator.ext <;> apply Linear.ext <;> funext v <;> exact add_comm _ _

theorem plus_null (a : Operator) : plus a null = a := by
  apply Operator.ext <;> apply Linear.ext <;> funext v <;> exact add_zero _

theorem null_plus (a : Operator) : plus null a = a := by rw [plus_comm, plus_null]

theorem prod_plus (a b c : Operator) :
    prod a (plus b c) = plus (prod a b) (prod a c) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v
  · rfl
  · exact a.b.map_add _ _

theorem plus_prod (a b c : Operator) :
    prod (plus a b) c = plus (prod a c) (prod b c) := by
  apply Operator.ext <;> apply Linear.ext <;> funext v
  · exact c.f.map_add _ _
  · rfl

theorem prod_null (a : Operator) : prod a null = null := by
  apply Operator.ext <;> apply Linear.ext <;> funext v
  · rfl
  · exact a.b.map_zero

theorem null_prod (a : Operator) : prod null a = null := by
  apply Operator.ext <;> apply Linear.ext <;> funext v
  · exact a.f.map_zero
  · rfl

def poly : Poly → Operator
  | [] => null
  | t :: ts => plus (atom t) (poly ts)

theorem poly_append (a b : Poly) : poly (a ++ b) = plus (poly a) (poly b) := by
  induction a with
  | nil => rw [List.nil_append, poly, null_plus]
  | cons t ts ih => rw [List.cons_append, poly, ih, poly, plus_assoc]

theorem poly_perm {a b : Poly} (h : a.Perm b) : poly a = poly b := by
  induction h with
  | nil => rfl
  | cons t h ih => rw [poly, poly, ih]
  | swap a b l =>
    rw [poly,poly,poly,poly,← plus_assoc,plus_comm (atom b),plus_assoc]
  | trans _ _ h k => exact h.trans k

theorem poly_adj (a : Poly) : poly (adj a) = star (poly a) := by
  induction a with
  | nil => rfl
  | cons t ts ih =>
    unfold adj at *
    rw [List.map_cons, poly, poly, ih, atom_star]
    rfl

attribute [local instance] lexOrd
open Std

abbrev Key := Nat × Nat
def entry (k : Key) (c : C) : Term := ⟨k.1,k.2,c.1,c.2⟩
def entries (m : Coefficients) := m.toList.map (fun (k,c) => entry k c)
def without (m : Coefficients) (k : Key) := m.filter (fun j _ => decide ¬ (k == j))

theorem entries_insert (m : Coefficients) (k : Key) (v : C) :
    poly (entries (m.insert k v)) =
    plus (atom (entry k v)) (poly (entries (without m k))) := by
  unfold entries without
  rw [TreeMap.toList_filter]
  exact poly_perm (List.Perm.map _ TreeMap.toList_insert_perm)

theorem entries_split (m : Coefficients) (k : Key) :
    poly (entries m) =
    plus (atom (entry k (m[k]?.getD (0,0)))) (poly (entries (without m k))) := by
  cases h : m[k]? with
  | some v =>
    have he : (m.insert k v).Equiv m := by
      apply TreeMap.Equiv.of_forall_constGet?_eq
      intro j
      simp only [TreeMap.getElem?_insert, Std.compare_eq_iff_eq]
      split
      · subst j; exact h.symm
      · rfl
    have he' := entries_insert m k v
    unfold entries at *
    rwa [he.toList_eq] at he'
  | none =>
    have he : (without m k).Equiv m := by
      apply TreeMap.Equiv.of_forall_constGet?_eq
      intro j
      rw [without, TreeMap.getElem?_filter']
      by_cases hkj : k = j
      · subst j; rw [h]; rfl
      · cases m[j]? <;> simp [hkj]
    unfold entries
    rw [he.toList_eq]
    change _ = plus (atom ⟨k.1,k.2,0,0⟩) _
    rw [atom_zero, null_plus]

theorem without_alter (m : Coefficients) (k : Key) (f : Option C → Option C) :
    (without (m.alter k f) k).toList = (without m k).toList := by
  apply TreeMap.Equiv.toList_eq
  apply TreeMap.Equiv.of_forall_constGet?_eq
  intro j
  simp only [without, TreeMap.getElem?_filter', TreeMap.getElem?_filter',
      TreeMap.getElem?_alter, Std.compare_eq_iff_eq]
  by_cases h : k = j
  · subst j; cases f m[k]? <;> cases m[k]? <;> simp [Option.filter]
  · simp [h]

theorem collect_step (m : Coefficients) (t : Term) :
    poly (entries (accumulate m t)) = plus (poly (entries m)) (atom t) := by
  let k := (t.x,t.z)
  let old := m[k]?.getD (0,0)
  let v := (old.1 + t.re, old.2 + t.im)
  have new_val : (accumulate m t)[k]?.getD (0,0) = v := by
    rw [accumulate, TreeMap.getElem?_alter]
    change (if compare k k = .eq then (if v == (0,0) then none else some v) else m[k]?).getD (0,0) = v
    rw [compare_self]
    by_cases h : v = (0,0) <;> simp [h]
  have h : poly (entries (without (accumulate m t) k)) = poly (entries (without m k)) := by
    unfold entries accumulate
    rw [without_alter]
  rw [entries_split (accumulate m t) k, new_val, h, entries_split m k]
  change plus (atom ⟨t.x,t.z,old.1 + t.re,old.2 + t.im⟩) _ = _
  rw [atom_add, plus_assoc, plus_comm (atom ⟨t.x,t.z,t.re,t.im⟩), ← plus_assoc]
  rfl

theorem collect_fold (m : Coefficients) (p : Poly) :
    poly (entries (p.foldl accumulate m)) = plus (poly (entries m)) (poly p) := by
  induction p generalizing m with
  | nil => rw [List.foldl_nil, poly, plus_null]
  | cons a p ih => rw [List.foldl_cons, ih, collect_step, plus_assoc, poly]

theorem empty_entries : poly (entries ∅) = null := rfl

theorem collect_eq {a b : Poly} (h : equal a b = true) : poly a = poly b := by
  have ha := collect_fold ∅ a
  have hb := collect_fold ∅ b
  rw [empty_entries, null_plus] at ha hb
  rw [← ha, ← hb]
  unfold entries
  rw [beq_iff_eq.mp h]

theorem collect_row (m : Coefficients) (a : Term) (b : Poly) :
    poly (entries (b.foldl (fun m t => accumulate m (word a t)) m)) =
    plus (poly (entries m)) (prod (atom a) (poly b)) := by
  induction b generalizing m with
  | nil => rw [List.foldl_nil, poly, prod_null, plus_null]
  | cons t ts ih => rw [List.foldl_cons, ih, collect_step, atom_prod, plus_assoc, poly, prod_plus]

theorem collect_mul (m : Coefficients) (a b : Poly) :
    poly (entries (a.foldl (fun m s => b.foldl (fun m t => accumulate m (word s t)) m) m)) =
    plus (poly (entries m)) (prod (poly a) (poly b)) := by
  induction a generalizing m with
  | nil => rw [List.foldl_nil, poly, null_prod, plus_null]
  | cons s ss ih => rw [List.foldl_cons, ih, collect_row, plus_assoc, poly, plus_prod]

theorem poly_mul (a b : Poly) : poly (mul a b) = prod (poly a) (poly b) := by
  have h := collect_mul ∅ a b
  rw [empty_entries, null_plus] at h
  exact h

theorem poly_one : poly one = unit := by
  change plus (atom ⟨0,0,1,0⟩) null = unit
  rw [plus_null, atom_one]

end RealizeCheck.Basis

namespace RealizeCheck
open Basis

/-- The finite Pauli calculus has a concrete computational-basis model.
    Equality of operators here entails equality on every input bit string. -/
def computationalBasis : Model where
  A := Operator
  add := Basis.plus
  mul := prod
  adj := star
  poly := poly
  assoc _ _ _ := rfl
  addComm := plus_comm
  mulAdd := prod_plus
  addMul := plus_prod
  oneMul a := by rw [poly_one]; rfl
  mulOne a := by rw [poly_one]; rfl
  zeroMul := null_prod
  mulZero := prod_null
  adjMul _ _ := rfl
  polyAdd := poly_append
  polyMul := poly_mul
  polyAdj := poly_adj
  polyWord a b := by simp only [poly,plus_null,atom_prod]
  collect := collect_eq

theorem computationalBasis_nontrivial :
    computationalBasis.poly one ≠ computationalBasis.poly [] := by
  change poly one ≠ null
  rw [poly_one]
  intro h
  have he := congrArg (fun a : Operator => (a.f.run (fun _ => (1,0)) 0).1) h
  exact (by decide : (1 : Rat) ≠ 0) he

theorem onBasis {k : Nat} {a b : Expr} (h : same k a b = true) (v : Ket) (n : Nat) :
    (show Operator from computationalBasis.eval a).f.run v n =
      (show Operator from computationalBasis.eval b).f.run v n := by
  rw [computationalBasis.sound h]

end RealizeCheck
