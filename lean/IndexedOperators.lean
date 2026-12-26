/- Loaded after RealizeCheck. Arbitrary-index relations in the word model. -/
namespace RealizeCheck
namespace Indexed
open Basis Std
attribute [local instance] lexOrd

theorem lower_succ (f i : Nat) : lower f (i+1) = lower f i + bit f i := by
  simp only [lower, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem lower_lt (f i : Nat) : lower f i < bit f i := by
  induction i with
  | zero => exact Nat.two_pow_pos _
  | succ i ih =>
    rw [lower_succ]
    have h : bit f i * 2 ≤ bit f (i+1) := by
      unfold bit
      rw [← Nat.pow_succ]
      exact Nat.pow_le_pow_right (by decide) (by omega)
    omega

theorem lower_test (f i g j : Nat) (hf : f < 3) (hg : g < 3) :
    (lower f i).testBit (3*j+g) = decide (f = g ∧ j < i) := by
  induction i with
  | zero => simp [lower]
  | succ i ih =>
    have h := Nat.two_pow_add_eq_or_of_lt (lower_lt f i) 1
    simp only [Nat.mul_one] at h
    rw [lower_succ, Nat.add_comm, bit, h, Nat.testBit_or, Nat.testBit_two_pow, ih]
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    omega

theorem sign_pow (z i : Nat) : sign z (2^i) = if z.testBit i then -1 else 1 := by
  have h : z &&& 2^i = if z.testBit i then 2^i else 0 := by
    apply Nat.eq_of_testBit_eq
    intro j
    by_cases hi : i = j
    · subst j; cases e : z.testBit i <;> simp [e]
    · cases z.testBit i <;> simp [hi]
  have hzero : ∀ j ≤ i, parity (2^i) j = 1 := by
    intro j
    induction j with
    | zero => intro; rfl
    | succ j ih =>
      intro hj
      rw [parity_succ, Nat.testBit_two_pow_of_ne (show i ≠ j by omega), ih (by omega)]
      rfl
  unfold sign
  rw [h]
  cases z.testBit i
  · simp only [Bool.false_eq_true, ↓reduceIte]; rfl
  · change parity (2^i) ((2^i).log2+1) = -1
    rw [Nat.log2_two_pow, parity_succ, Nat.testBit_two_pow_self, hzero i (by omega)]
    rfl

theorem sign_lower (f i g j : Nat) (hf : f < 3) (hg : g < 3) :
    sign (lower f i) (bit g j) = if f = g ∧ j < i then -1 else 1 := by
  rw [bit, sign_pow, lower_test f i g j hf hg]
  simp

theorem sign_bit (f i g j : Nat) (hf : f < 3) (hg : g < 3) :
    sign (bit f i) (bit g j) = if f = g ∧ i = j then -1 else 1 := by
  rw [bit, bit, sign_pow, Nat.testBit_two_pow]
  have h : 3*i+f = 3*j+g ↔ f = g ∧ i = j := by omega
  simp [h]

theorem sign_end (z : Nat) : sign z 0 = 1 := by rw [sign,Nat.and_zero]; rfl

variable (M : Model)

theorem atomAdd (x z : Nat) (a b c d : Rat) :
    M.add (M.poly [⟨x,z,a,b⟩]) (M.poly [⟨x,z,c,d⟩]) = M.poly [⟨x,z,a+c,b+d⟩] := by
  rw [← M.polyAdd]
  apply M.collect
  apply beq_iff_eq.mpr
  apply TreeMap.Equiv.toList_eq
  apply TreeMap.Equiv.of_forall_constGet?_eq
  intro k
  simp only [List.cons_append, List.nil_append, List.foldl_cons, List.foldl_nil, accumulate,
    TreeMap.getElem?_alter, Std.compare_eq_iff_eq]
  by_cases h : (x,z) = k
  · subst k
    by_cases he : a = 0 ∧ b = 0
    · simp_all [Rat.zero_add]
    · simp [Rat.zero_add, he]
  · simp [h]

theorem atomZero (x z : Nat) : M.poly [⟨x,z,0,0⟩] = M.poly [] := by
  apply M.collect
  apply beq_iff_eq.mpr
  apply TreeMap.Equiv.toList_eq
  apply TreeMap.Equiv.of_forall_constGet?_eq
  intro k
  simp [accumulate, TreeMap.getElem?_alter, Rat.zero_add]

theorem swap (a b c d : Poly) :
    M.add (M.add (M.poly a) (M.poly b)) (M.add (M.poly c) (M.poly d)) =
    M.add (M.add (M.poly a) (M.poly c)) (M.add (M.poly b) (M.poly d)) := by
  have assoc (a b c : Poly) : M.add (M.add (M.poly a) (M.poly b)) (M.poly c) =
      M.add (M.poly a) (M.add (M.poly b) (M.poly c)) := by simp only [← M.polyAdd, List.append_assoc]
  rw [← M.polyAdd c d, ← M.polyAdd b d, assoc, assoc a c, M.polyAdd c d, M.polyAdd b d,
    ← assoc b c, ← assoc c b, M.addComm (M.poly b)]

theorem commute (a b : Term) (h : sign a.z b.x = sign b.z a.x) :
    M.mul (M.poly [a]) (M.poly [b]) = M.mul (M.poly [b]) (M.poly [a]) := by
  rw [← M.polyWord, ← M.polyWord]
  have h' : word a b = word b a := by
    simp only [word, h, Nat.xor_comm b.x a.x, Nat.xor_comm b.z a.z]
    congr 1 <;> grind
  rw [h']

def antiOp (a b : M.A) := M.add (M.mul a b) (M.mul b a)

theorem cancel (a b : Term) (h : sign a.z b.x = -sign b.z a.x) :
    antiOp M (M.poly [a]) (M.poly [b]) = M.poly [] := by
  rw [antiOp, ← M.polyWord, ← M.polyWord]
  simp only [word, h, Nat.xor_comm b.x a.x, Nat.xor_comm b.z a.z, atomAdd]
  rw [← atomZero M (a.x ^^^ b.x) (a.z ^^^ b.z)]
  congr 3 <;> grind

theorem antiAppend (a b c : Poly)
    (ha : antiOp M (M.poly a) (M.poly c) = M.poly [])
    (hb : antiOp M (M.poly b) (M.poly c) = M.poly []) :
    antiOp M (M.poly (a ++ b)) (M.poly c) = M.poly [] := by
  unfold antiOp at *
  rw [M.polyAdd, M.addMul, M.mulAdd]
  simp only [← M.polyMul] at *
  rw [swap, ha, hb, ← M.polyAdd, List.nil_append]

theorem antiFlip (a b : M.A) : antiOp M a b = antiOp M b a := M.addComm _ _

def A (i : Nat) : Term := ⟨bit 2 i, lower 2 i, 1/2, 0⟩
def B (i : Nat) (s : Rat) : Term := ⟨bit 2 i, lower 2 (i+1), s, 0⟩
def fermion (i : Nat) (s : Rat) := [A i] ++ [B i s]

theorem destroy (i : Nat) : op .destroy i = fermion i (-1/2) := by
  simp [op, fermion, B, A, lower_succ]
  decide

theorem create (i : Nat) : op .create i = fermion i (1/2) := by
  simp [op, fermion, B, A, lower_succ]
  decide

theorem fermion_adj (i : Nat) (s : Rat) :
    M.adj (M.poly (fermion i s)) = M.poly (fermion i (-s)) := by
  rw [← M.polyAdj]
  simp [adj, fermion, A, B, sign_lower 2 _ 2 _ (by decide) (by decide)] <;> grind

theorem fermion_anti_ne (i j : Nat) (s t : Rat) (h : i ≠ j) :
    antiOp M (M.poly (fermion i s)) (M.poly (fermion j t)) = M.poly [] := by
  unfold fermion
  apply antiAppend <;> rw [antiFlip] <;> apply antiAppend <;> apply cancel <;>
    simp [A, B, sign_lower 2 _ 2 _ (by decide) (by decide)] <;> grind

theorem car_prod (i : Nat) (s t : Rat) :
    M.mul (M.poly (fermion i s)) (M.poly (fermion i t)) =
      M.poly [⟨0,0,1/2*(1/2)-s*t,0⟩, ⟨0,lower 2 i ^^^ lower 2 (i+1), 1/2*t-s*(1/2),0⟩] := by
  unfold fermion
  rw [M.polyAdd, M.polyAdd, M.addMul, M.mulAdd, M.mulAdd, M.addComm (M.mul (M.poly [B i s]) _)]
  simp only [← M.polyWord]
  rw [swap]
  simp only [A, B, word, sign_lower 2 _ 2 _ (by decide) (by decide),
    Nat.xor_self, Nat.xor_comm (lower 2 (i+1)) (lower 2 i), atomAdd]
  rw [← M.polyAdd]
  simp only [List.cons_append, List.nil_append]
  simp <;> congr 4 <;> grind

theorem car_square (i : Nat) (s : Rat) (hs : s * s = 1/2*(1/2)) :
    M.mul (M.poly (fermion i s)) (M.poly (fermion i s)) = M.poly [] := by
  rw [car_prod, hs, Rat.mul_comm s, Rat.sub_self, Rat.sub_self]
  change M.poly ([_] ++ [_]) = _
  rw [M.polyAdd, atomZero, atomZero, ← M.polyAdd, List.nil_append]

theorem car_unit (i : Nat) (s : Rat) (hs : s * s = 1/2*(1/2)) :
    antiOp M (M.poly (fermion i s)) (M.adj (M.poly (fermion i s))) = M.poly one := by
  rw [antiOp, fermion_adj, car_prod, car_prod]
  change M.add (M.poly ([_] ++ [_])) (M.poly ([_] ++ [_])) = _
  rw [M.polyAdd, M.polyAdd, swap, atomAdd, atomAdd]
  have h : 1/2*(1/2)-s*(-s)+(1/2*(1/2)-(-s)*s) = 1 := by grind
  have h' : 1/2*(-s)-s*(1/2)+(1/2*s-(-s)*(1/2)) = 0 := by grind
  rw [h,h', Rat.zero_add, atomZero, ← M.polyAdd, List.append_nil]
  rfl

theorem spinOrMajorana (k : Kind) (i : Nat) (h : k ≠ .create ∧ k ≠ .destroy) :
    M.adj (M.poly (op k i)) = M.poly (op k i) ∧
    M.mul (M.poly (op k i)) (M.poly (op k i)) = M.poly one := by
  cases k <;> try simp at h
  all_goals
    constructor
    · rw [← M.polyAdj]
      simp [op, adj, sign_zero, sign_end, sign_lower 1 _ 1 _ (by decide) (by decide),
        sign_bit 0 _ 0 _ (by decide) (by decide)] <;> grind
    · simp only [op, ← M.polyWord]
      simp [word, sign_zero, sign_end, sign_lower 1 _ 1 _ (by decide) (by decide),
        sign_bit 0 _ 0 _ (by decide) (by decide), one, scalar] <;> congr 3 <;> decide +kernel

def isCar (k : Kind) := k == .destroy || k == .create

def isSpin (k : Kind) := !isCar k && !(k == .majorana)

theorem spinComm (k l : Kind) (i j : Nat) (hk : isSpin k = true) (hl : isSpin l = true) (h : i ≠ j) :
    M.mul (M.poly (op k i)) (M.poly (op l j)) = M.mul (M.poly (op l j)) (M.poly (op k i)) := by
  cases k <;> cases l <;> try first | exact False.elim ((by decide : ¬ _ = true) hk) | exact False.elim ((by decide : ¬ _ = true) hl)
  all_goals apply commute <;> simp [sign_zero, sign_end, sign_bit 0 _ 0 _ (by decide) (by decide), h, Ne.symm h]

theorem spinAnti (k l : Kind) (i : Nat) (hk : isSpin k = true) (hl : isSpin l = true) (h : k ≠ l) :
    antiOp M (M.poly (op k i)) (M.poly (op l i)) = M.poly [] := by
  cases k <;> cases l <;> try first | exact False.elim ((by decide : ¬ _ = true) hk) | exact False.elim ((by decide : ¬ _ = true) hl) | exact False.elim (h rfl)
  all_goals apply cancel <;> simp [sign_zero, sign_end, sign_bit 0 _ 0 _ (by decide) (by decide)] <;> decide

theorem oriented (i : Nat) :
    M.mul (M.poly (op .x i)) (M.poly (op .y i)) =
    M.mul (M.poly (scalar 0 1)) (M.poly (op .z i)) := by
  simp only [op, scalar, ← M.polyWord]
  simp [word, sign_zero, Rat.add_zero, Rat.zero_add]

theorem majoranaAnti (i j : Nat) (h : i ≠ j) :
    antiOp M (M.poly (op .majorana i)) (M.poly (op .majorana j)) = M.poly [] := by
  apply cancel
  simp [sign_lower 1 _ 1 _ (by decide) (by decide)]
  grind

theorem majoranaSpin (k : Kind) (i j : Nat) (hk : isSpin k = true) :
    M.mul (M.poly (op .majorana i)) (M.poly (op k j)) =
    M.mul (M.poly (op k j)) (M.poly (op .majorana i)) := by
  cases k <;> try exact False.elim ((by decide : ¬ _ = true) hk)
  all_goals apply commute <;> simp [sign_zero, sign_end, sign_lower 1 _ 0 _ (by decide) (by decide),
    sign_bit 0 _ 1 _ (by decide) (by decide)]

theorem carComm (k : Kind) (i j : Nat) (s : Rat) (hk : isCar k = false) :
    M.mul (M.poly (fermion i s)) (M.poly (op k j)) =
    M.mul (M.poly (op k j)) (M.poly (fermion i s)) := by
  rw [fermion, M.polyAdd, M.addMul, M.mulAdd]
  cases k <;> try exact False.elim ((by decide : ¬ _ = false) hk)
  all_goals
    congr 1 <;> apply commute <;>
      simp [A, B, sign_zero, sign_end, sign_lower 2 _ 0 _ (by decide) (by decide),
        sign_lower 2 _ 1 _ (by decide) (by decide), sign_lower 1 _ 2 _ (by decide) (by decide),
        sign_bit 0 _ 2 _ (by decide) (by decide)]

inductive Turn where
  | keep | forward | backward

structure SiteBasis where
  turn : Turn
  exchange : Bool

def axis (b : SiteBasis) : Kind → Kind
  | .x => match b.turn with | .keep => .x | .forward => .y | .backward => .z
  | .y => match b.turn with | .keep => .y | .forward => .z | .backward => .x
  | .z => match b.turn with | .keep => .z | .forward => .x | .backward => .y
  | .majorana => .majorana
  | .destroy => if b.exchange then .create else .destroy
  | .create => if b.exchange then .destroy else .create

theorem axisCar (b : SiteBasis) (k : Kind) : isCar (axis b k) = isCar k := by
  rcases b with ⟨t,f⟩
  cases t <;> cases f <;> cases k <;> rfl

theorem axisMajorana (b : SiteBasis) (k : Kind) :
    axis b k = .majorana ↔ k = .majorana := by
  rcases b with ⟨t,f⟩
  cases t <;> cases f <;> cases k <;> simp [axis]

theorem axisSpin (b : SiteBasis) (k : Kind) : isSpin (axis b k) = isSpin k := by
  rcases b with ⟨t,f⟩
  cases t <;> cases f <;> cases k <;> rfl

theorem axisNe (b : SiteBasis) (k l : Kind) (h : k ≠ l) : axis b k ≠ axis b l := by
  let inv : SiteBasis := ⟨match b.turn with
    | .keep => .keep | .forward => .backward | .backward => .forward, b.exchange⟩
  have left (k : Kind) : axis inv (axis b k) = k := by
    unfold inv
    rcases b with ⟨t,f⟩
    cases t <;> cases f <;> cases k <;> rfl
  exact fun p => h ((left _).symm.trans ((congrArg (axis inv) p).trans (left _)))

theorem orientedBasis (b : SiteBasis) (i : Nat) :
    M.mul (M.poly (op (axis b .x) i)) (M.poly (op (axis b .y) i)) =
    M.mul (M.poly (scalar 0 1)) (M.poly (op (axis b .z) i)) := by
  rcases b with ⟨t,f⟩
  cases t
  · exact oriented M i
  all_goals
    simp only [axis, op, scalar, ← M.polyWord]
    simp [word, sign_zero, sign_end, sign_bit 0 i 0 i (by decide) (by decide)]
    all_goals congr 3 <;> decide +kernel

/-- Extend a basis chosen for each site to all computational modes. -/
noncomputable def basisFor {α : Type} (key : α → Nat) (choose : α → SiteBasis)
    (n : Nat) : SiteBasis := by
  classical
  exact if h : ∃ i, key i = n then choose h.choose else ⟨.keep, false⟩

theorem basisFor_apply {α : Type} {key : α → Nat} {choose : α → SiteBasis}
    (inj : ∀ {x y}, key x = key y → x = y) (i : α) :
    basisFor key choose (key i) = choose i := by
  have h : ∃ j, key j = key i := ⟨i, rfl⟩
  unfold basisFor
  rw [dite_eq_left h, inj h.choose_spec]

variable (basis : Nat → SiteBasis)

def row (k : Kind) (i : Nat) : Image := ⟨k,i,.leaf (op (axis (basis i) k) i)⟩

theorem eqKind (k l : Kind) : (k == l) = true ↔ k = l := by
  cases k <;> cases l <;> simp <;> decide

theorem carCases (k : Kind) (h : isCar k = true) : k = .destroy ∨ k = .create := by
  simpa [isCar, eqKind] using h

theorem notCar (k : Kind) (h : isCar k = false) : k ≠ .create ∧ k ≠ .destroy := by
  cases k <;> simp <;> exact False.elim ((by decide : ¬ _ = false) h)

def carSign (b : SiteBasis) : Rat := if b.exchange then 1/2 else -1/2

theorem evalAnnihilator (k : Kind) (i : Nat) (h : isCar k = true) :
    M.eval (annihilator (row basis k i)) = M.poly (fermion i (carSign (basis i))) := by
  rcases carCases k h with rfl | rfl
  · change M.poly (op (axis (basis i) .destroy) i) = _
    cases e : (basis i).exchange <;> simp [axis, carSign, e, destroy, create]
  · change M.adj (M.poly (op (axis (basis i) .create) i)) = _
    cases e : (basis i).exchange <;> simp [axis, carSign, e, destroy, create, fermion_adj] <;>
      congr 2 <;> decide +kernel

theorem unaryOK (k : Kind) (i : Nat) :
    ∀ e ∈ unary (row basis k i), M.eval e.1 = M.eval e.2 := by
  unfold unary
  split
  · rename_i h
    change isCar k = true at h
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
      anti, Model.eval, row]
    rcases carCases _ ((axisCar (basis i) k).trans h) with eq | eq <;> rw [eq]
    · rw [destroy]
      exact ⟨car_square M i _ (by decide +kernel), car_unit M i _ (by decide +kernel)⟩
    · rw [create]
      exact ⟨car_square M i _ (by decide +kernel), car_unit M i _ (by decide +kernel)⟩
  · rename_i h
    change ¬ isCar k = true at h
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
      Model.eval, row]
    exact spinOrMajorana M _ i (notCar _ ((axisCar (basis i) k).trans (Bool.eq_false_iff.mpr h)))

theorem commuteMixed (k l : Kind) (i j : Nat) (h : ¬ (isCar k = true ∧ isCar l = true))
    (h' : ¬ (k = .majorana ∧ l = .majorana))
    (diff : isCar k = true ∨ isCar l = true ∨ k = .majorana ∨ l = .majorana ∨ i ≠ j) :
    M.mul (M.poly (op k i)) (M.poly (op l j)) = M.mul (M.poly (op l j)) (M.poly (op k i)) := by
  cases hk : isCar k <;> cases hl : isCar l
  · by_cases ha : k = .majorana
    · subst k
      exact majoranaSpin M l i j (by simp [isSpin, hl]; grind [eqKind])
    by_cases hb : l = .majorana
    · subst l
      exact (majoranaSpin M k j i (by simp [isSpin, hk]; grind [eqKind])).symm
    apply spinComm M k l i j <;> simp [isSpin, hk, hl] <;> grind [eqKind]
  · rcases carCases l hl with rfl | rfl
    · rw [destroy]; exact (carComm M k j i _ hk).symm
    · rw [create]; exact (carComm M k j i _ hk).symm
  · rcases carCases k hk with rfl | rfl
    · rw [destroy]; exact carComm M l i j _ hl
    · rw [create]; exact carComm M l i j _ hl
  · exact False.elim (h ⟨hk, hl⟩)

theorem carPair (k l : Kind) (i j : Nat) (hk : isCar k = true) (hl : isCar l = true) :
    ∀ e ∈ pair [] (row basis k i) (row basis l j), M.eval e.1 = M.eval e.2 := by
  unfold pair
  have ha : car (row basis k i) = true := hk
  have hb : car (row basis l j) = true := hl
  simp only [ha, hb, Bool.and_self, ↓reduceIte]
  split
  · rename_i h
    change (i == j) = true at h
    obtain rfl := beq_iff_eq.mp h
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
      evalAnnihilator M basis k i hk, evalAnnihilator M basis l i hl]
  · rename_i h
    change ¬(i == j) = true at h
    have hne : i ≠ j := by simpa using h
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
      anti, Model.eval, evalAnnihilator M basis k i hk, evalAnnihilator M basis l j hl, fermion_adj]
    exact ⟨fermion_anti_ne M i j _ _ hne, fermion_anti_ne M i j _ _ hne⟩

def rows (xs : List (Kind × Nat)) := xs.map (fun (k,i) => row basis k i)

theorem pairOK (xs : List (Kind × Nat)) (k l : Kind) (i j : Nat) :
    ∀ e ∈ pair (rows basis xs) (row basis k i) (row basis l j), M.eval e.1 = M.eval e.2 := by
  by_cases hc : isCar k = true ∧ isCar l = true
  · have ha : car (row basis k i) = true := hc.1
    have hb : car (row basis l j) = true := hc.2
    simpa only [pair, ha, hb, Bool.and_self, ↓reduceIte] using carPair M basis k l i j hc.1 hc.2
  have ca : car (row basis k i) = isCar k := rfl
  have cb : car (row basis l j) = isCar l := rfl
  simp only [pair, ca, cb, Bool.and_eq_true, hc, ↓reduceIte]
  intro e he
  simp only [row, beq_iff_eq] at he
  split at he
  · rename_i h
    simp only [eqKind] at h
    rcases h with ⟨rfl, rfl⟩
    split at he
    · rename_i h; subst j
      obtain rfl := List.mem_singleton.mp he
      rfl
    · rename_i h
      obtain rfl := List.mem_singleton.mp he
      exact majoranaAnti M i j h
  · rename_i hm
    simp only [eqKind] at hm
    split at he
    · rename_i diff
      simp only [Bool.or_eq_true, eqKind, bne_iff_ne] at diff
      obtain rfl := List.mem_singleton.mp he
      apply commuteMixed M (axis (basis i) k) (axis (basis j) l) i j <;>
        simp only [axisCar, axisMajorana] <;> grind
    · rename_i same
      simp only [Bool.or_eq_true, eqKind, bne_iff_ne] at same
      have hk : isSpin k = true := by simp [isSpin]; grind [eqKind]
      have hl : isSpin l = true := by simp [isSpin]; grind [eqKind]
      have hij : i = j := by grind
      subst j
      split at he
      · rename_i h
        obtain rfl := (eqKind k l).mp h
        obtain rfl := List.mem_singleton.mp he
        rfl
      · rename_i h
        rcases List.mem_cons.mp he with rfl | he
        · exact spinAnti M _ _ i ((axisSpin (basis i) k).trans hk)
            ((axisSpin (basis i) l).trans hl) (axisNe _ k l (by grind [eqKind]))
        split at he
        · rename_i hxy
          simp only [eqKind] at hxy
          rcases hxy with ⟨rfl,rfl⟩
          obtain ⟨c, hc', he⟩ := List.mem_filterMap.mp he
          obtain ⟨⟨axis,n⟩,_,rfl⟩ := List.mem_map.mp hc'
          simp only [row] at he
          by_cases hz : (axis == Kind.z) = true ∧ n = i
          · simp only [hz] at he
            simp only [eqKind] at hz
            rcases hz with ⟨rfl,rfl⟩
            cases he
            exact orientedBasis M _ _
          · simp [hz] at he
        · contradiction

end Indexed

theorem canonical_hermitian (M : Model) (k : Kind) (i : Nat) (h : k ≠ .create ∧ k ≠ .destroy) :
    M.adj (M.poly (op k i)) = M.poly (op k i) :=
  (Indexed.spinOrMajorana M k i h).1

theorem canonical_square (M : Model) (k : Kind) (i : Nat) (h : k ≠ .create ∧ k ≠ .destroy) :
    M.mul (M.poly (op k i)) (M.poly (op k i)) = M.poly one :=
  (Indexed.spinOrMajorana M k i h).2

/-- Any selection of generators at any natural-number modes satisfies the
presentation, including duplicate rows, adjoint CAR partners and mixed
families. No upper bound or enumeration of the modes is required. -/
theorem basis_realizes (M : Model) (basis : Nat → Indexed.SiteBasis) (rows : List (Kind × Nat)) :
    M.realizes (Indexed.rows basis rows) := by
  intro e he
  obtain ⟨a,ha,he⟩ := List.mem_flatMap.mp he
  obtain ⟨⟨k,i⟩,_,rfl⟩ := List.mem_map.mp ha
  rcases List.mem_append.mp he with hu | hp
  · exact Indexed.unaryOK M basis k i e hu
  · obtain ⟨b,hb,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨⟨l,j⟩,_,rfl⟩ := List.mem_map.mp hb
    exact Indexed.pairOK M basis rows k l i j e hp

theorem canonical_realizes (M : Model) (rows : List (Kind × Nat)) :
    M.realizes (rows.map fun (k,i) => Image.mk k i (.leaf (op k i))) := by
  have eq (k : Kind) : Indexed.axis ⟨.keep, false⟩ k = k := by cases k <;> rfl
  simpa only [Indexed.rows, Indexed.row, eq] using
    basis_realizes M (fun _ => ⟨.keep, false⟩) rows

end RealizeCheck
