import WeylLib.SchriefferWolff.PauliString
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Basic.Complex.Basic
import Mathlib.Data.Rat.Cast.CharZero
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
# Faithful `*-algebra` embedding for `RealizeCheck` Pauli polynomials

This module bridges the executable Pauli-string polynomial algebra of `RealizeCheck.lean`
(`Term`, `sign`, `word`, `mul`, `adj`, and the Jordan–Wigner spin / Majorana / CAR
generators) into actual Mathlib complex matrices `Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ`
via `WeylLib.SchriefferWolff.pauliString`:

1. **Bit-vector parity agreement (`sign_eq_bitSign`)**: Proves that the executable bitwise
   parity `sign z x` agrees with `bitSign ℂ (bitsOf N z ⬝ᵥ bitsOf N x)` whenever `z < 2 ^ N`
   or `x < 2 ^ N`.
2. **Multiplicative and `*-algebra` homomorphisms (`evalTerm_mul`, `evalPoly_mul`,
   `evalTerm_adj`, `evalPoly_adj`)**: Proves that `evalPoly N` is both a ring homomorphism
   and a genuine Hermitian adjoint homomorphism `(evalPoly N p)ᴴ = evalPoly N (polyAdj p)`
   with respect to Mathlib's `Matrix.conjTranspose`.
3. **Jordan–Wigner Majorana and CAR matrix relations**: Proves on actual complex matrices
   in `Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ` (for `3 * i + 2 < N`):
   - Majorana Hermiticity (`γᵢᴴ = γᵢ`), involution (`γᵢ² = 1`), and anticommutation
     (`γᵢ γⱼ + γⱼ γᵢ = 0` for `i ≠ j`);
   - CAR adjoint duality (`(cᵢ†)ᴴ = cᵢ`, `cᵢᴴ = cᵢ†`), canonical anticommutation
     (`cᵢ† cᵢ + cᵢ cᵢ† = 1`), and nilpotence (`(cᵢ†)² = 0`, `cᵢ² = 0`).
-/

namespace WeylLib.RealizeBridge

open Finset Matrix WeylLib.SchriefferWolff
open scoped Matrix

/-- Pauli word `X^x Z^z` with Gaussian rational coefficient `re + im * i`,
matching `RealizeCheck.Term`. -/
structure PauliTerm where
  x : ℕ
  z : ℕ
  re : ℚ
  im : ℚ
  deriving DecidableEq, Repr

/-- Support bound stating that both bitmasks fit inside an `N`-qubit register. -/
def InRange (N : ℕ) (t : PauliTerm) : Prop :=
  t.x < 2 ^ N ∧ t.z < 2 ^ N

/-- Bitwise parity over bit positions `0, ..., k - 1`, matching `RealizeCheck.parity`. -/
def parity (m k : ℕ) : ℚ :=
  (List.range k).foldl (fun s j => if m.testBit j then -s else s) 1

/-- Exchange sign `(-1)^(popcount (z &&& x))`, matching `RealizeCheck.sign`. -/
def sign (z x : ℕ) : ℚ :=
  let m := z &&& x
  parity m (m.log2 + 1)

/-- Multiplication of two Pauli terms, matching `RealizeCheck.word`. -/
def wordMul (a b : PauliTerm) : PauliTerm :=
  let s := sign a.z b.x
  ⟨a.x ^^^ b.x, a.z ^^^ b.z,
    s * (a.re * b.re - a.im * b.im), s * (a.re * b.im + a.im * b.re)⟩

/-- Polynomial product by bilinear expansion of `wordMul`. -/
def polyMul (p q : List PauliTerm) : List PauliTerm :=
  p.flatMap fun a => q.map fun b => wordMul a b

/-- Hermitian adjoint of a Pauli term, matching `RealizeCheck.adj`. -/
def termAdj (a : PauliTerm) : PauliTerm :=
  ⟨a.x, a.z, sign a.z a.x * a.re, -sign a.z a.x * a.im⟩

/-- Hermitian adjoint of a Pauli polynomial, matching `RealizeCheck.adj`. -/
def polyAdj (p : List PauliTerm) : List PauliTerm :=
  p.map termAdj

/-- Bit position for `(factor, mode)`, matching `RealizeCheck.bit`. -/
def bit (factor mode : ℕ) : ℕ :=
  2 ^ (3 * mode + factor)

/-- Jordan–Wigner lower-mode `Z`-string mask, matching `RealizeCheck.lower`. -/
def lower (factor mode : ℕ) : ℕ :=
  (List.range mode).foldl (fun mask j => mask + bit factor j) 0

/-- Pauli `X` generator on spin mode `i`. -/
def opX (i : ℕ) : List PauliTerm := [⟨bit 0 i, 0, 1, 0⟩]

/-- Pauli `Y` generator on spin mode `i`. -/
def opY (i : ℕ) : List PauliTerm := [⟨bit 0 i, bit 0 i, 0, 1⟩]

/-- Pauli `Z` generator on spin mode `i`. -/
def opZ (i : ℕ) : List PauliTerm := [⟨0, bit 0 i, 1, 0⟩]

/-- Jordan–Wigner Majorana generator `γᵢ`, matching `RealizeCheck.op .majorana i`. -/
def opMajorana (i : ℕ) : List PauliTerm := [⟨bit 1 i, lower 1 i, 1, 0⟩]

/-- Jordan–Wigner fermionic creation operator `cᵢ†`, matching `RealizeCheck.op .create i`. -/
def opCreate (i : ℕ) : List PauliTerm :=
  let x := bit 2 i
  let z := lower 2 i
  [⟨x, z, 1 / 2, 0⟩, ⟨x, z + x, 1 / 2, 0⟩]

/-- Jordan–Wigner fermionic annihilation operator `cᵢ`, matching `RealizeCheck.op .destroy i`. -/
def opDestroy (i : ℕ) : List PauliTerm :=
  let x := bit 2 i
  let z := lower 2 i
  [⟨x, z, 1 / 2, 0⟩, ⟨x, z + x, -1 / 2, 0⟩]

/-- Convert a natural-number bitmask to a `ZMod 2`-valued vector on `Fin N`. -/
def bitsOf (N n : ℕ) : Fin N → ZMod 2 :=
  fun j => if n.testBit j.val then 1 else 0

/-- Gaussian rational scalar embedded into `ℂ`. -/
def coeffComplex (re im : ℚ) : ℂ :=
  (re : ℂ) + (im : ℂ) * Complex.I

/-- Matrix denotation of a single Pauli term on `N` qubits. -/
noncomputable def evalTerm (N : ℕ) (t : PauliTerm) :
    Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ :=
  coeffComplex t.re t.im • pauliString ℂ (bitsOf N t.x, bitsOf N t.z)

/-- Matrix denotation of a Pauli polynomial on `N` qubits. -/
noncomputable def evalPoly (N : ℕ) (p : List PauliTerm) :
    Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ :=
  (p.map (evalTerm N)).sum

theorem evalPoly_cons (N : ℕ) (a : PauliTerm) (rest : List PauliTerm) :
    evalPoly N (a :: rest) = evalTerm N a + evalPoly N rest := by
  simp only [evalPoly, List.map_cons, List.sum_cons]

theorem evalPoly_append (N : ℕ) (p q : List PauliTerm) :
    evalPoly N (p ++ q) = evalPoly N p + evalPoly N q := by
  simp only [evalPoly, List.map_append, List.sum_append]

section PauliAdjoint

/-- Conjugate transpose of a Pauli string `X^x Z^z` over `ℂ`:
`(X^x Z^z)ᴴ = (-1)^(z ⬝ᵥ x) X^x Z^z`. -/
theorem pauliString_conjTranspose {ι : Type*} [Fintype ι] [DecidableEq ι]
    (v : (ι → ZMod 2) × (ι → ZMod 2)) :
    (pauliString ℂ v)ᴴ = bitSign ℂ (v.2 ⬝ᵥ v.1) • pauliString ℂ v := by
  have hv1 : v.1 + v.1 = 0 := funext fun i => CharTwo.add_self_eq_zero (v.1 i)
  have hstar : ∀ s : ZMod 2, star (bitSign ℂ s) = bitSign ℂ s := fun s => by
    rcases zmod_two_eq_zero_or_one s with rfl | rfl <;> simp [bitSign]
  ext a b
  simp only [Matrix.conjTranspose_apply, pauliString, Matrix.of_apply, Matrix.smul_apply,
    smul_eq_mul]
  have hab : (b = a + v.1) ↔ (a = b + v.1) := by
    constructor <;> intro h
    · rw [h, add_assoc, hv1, add_zero]
    · rw [h, add_assoc, hv1, add_zero]
  by_cases h : a = b + v.1
  · have h' : b = a + v.1 := hab.mpr h
    rw [if_pos h', if_pos h, hstar, h, dotProduct_add, bitSign_add, mul_comm]
  · have h' : b ≠ a + v.1 := fun hb => h (hab.mp hb)
    rw [if_neg h', if_neg h, star_zero, mul_zero]

end PauliAdjoint

section BitParity

theorem bitsOf_zero (N : ℕ) : bitsOf N 0 = 0 := by
  funext j
  simp [bitsOf]

theorem bitsOf_xor (N a b : ℕ) : bitsOf N (a ^^^ b) = bitsOf N a + bitsOf N b := by
  funext j
  simp only [bitsOf, Pi.add_apply, Nat.testBit_xor]
  cases a.testBit j.val <;> cases b.testBit j.val <;> decide

theorem parity_succ (m k : ℕ) :
    parity m (k + 1) = if m.testBit k then -parity m k else parity m k := by
  simp only [parity, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem parity_zero_left (k : ℕ) : parity 0 k = 1 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [parity_succ, ih]

private theorem parity_eq_of_ge {m a b : ℕ} (hab : a ≤ b)
    (h : ∀ j, a ≤ j → m.testBit j = false) :
    parity m b = parity m a := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [Nat.add_succ, parity_succ, h (a + d) (Nat.le_add_right a d)]
    simpa using ih

theorem parity_eq_of_lt_two_pow {m N : ℕ} (hm : m < 2 ^ N) :
    parity m (m.log2 + 1) = parity m N := by
  by_cases hm0 : m = 0
  · subst hm0
    rw [parity_zero_left, parity_zero_left]
  · have hlog : m.log2 < N := (Nat.log2_lt hm0).mpr hm
    symm
    refine parity_eq_of_ge (by omega) fun j hj => ?_
    exact Nat.testBit_lt_two_pow ((Nat.log2_lt hm0).mp (by omega))

theorem parity_cast_eq_bitSign (m N : ℕ) :
    ((parity m N : ℚ) : ℂ) =
      bitSign ℂ (∑ j : Fin N, if m.testBit j.val then (1 : ZMod 2) else 0) := by
  induction N with
  | zero => simp [parity]
  | succ k ih =>
    rw [parity_succ, Fin.sum_univ_castSucc, bitSign_add]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [← ih]
    by_cases hbit : m.testBit k = true
    · rw [if_pos hbit, if_pos hbit, Rat.cast_neg,
        bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), mul_neg_one]
    · rw [if_neg hbit, if_neg hbit, bitSign_zero, mul_one]

theorem dotProduct_bitsOf (N z x : ℕ) :
    bitsOf N z ⬝ᵥ bitsOf N x =
      ∑ j : Fin N, if (z &&& x).testBit j.val then (1 : ZMod 2) else 0 := by
  unfold dotProduct
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [bitsOf, Nat.testBit_and]
  cases z.testBit j.val <;> cases x.testBit j.val <;> simp

/-- The executable bit-parity `sign z x` agrees with `bitSign ℂ (bitsOf N z ⬝ᵥ bitsOf N x)`
whenever `x < 2 ^ N`. -/
theorem sign_eq_bitSign_of_lt_right {N z x : ℕ} (hx : x < 2 ^ N) :
    ((sign z x : ℚ) : ℂ) = bitSign ℂ (bitsOf N z ⬝ᵥ bitsOf N x) := by
  unfold sign
  have hlt : z &&& x < 2 ^ N := Nat.and_lt_two_pow z hx
  rw [parity_eq_of_lt_two_pow hlt, parity_cast_eq_bitSign, dotProduct_bitsOf]

/-- The executable bit-parity `sign z x` agrees with `bitSign ℂ (bitsOf N z ⬝ᵥ bitsOf N x)`
whenever `z < 2 ^ N`. -/
theorem sign_eq_bitSign {N z x : ℕ} (hz : z < 2 ^ N) :
    ((sign z x : ℚ) : ℂ) = bitSign ℂ (bitsOf N z ⬝ᵥ bitsOf N x) := by
  unfold sign
  have hlt : z &&& x < 2 ^ N := by
    rw [Nat.and_comm]
    exact Nat.and_lt_two_pow x hz
  rw [parity_eq_of_lt_two_pow hlt, parity_cast_eq_bitSign, dotProduct_bitsOf]

end BitParity

section AlgebraHomomorphism

theorem inRange_wordMul {N : ℕ} {a b : PauliTerm} (ha : InRange N a) (hb : InRange N b) :
    InRange N (wordMul a b) :=
  ⟨Nat.xor_lt_two_pow ha.1 hb.1, Nat.xor_lt_two_pow ha.2 hb.2⟩

theorem inRange_termAdj {N : ℕ} {a : PauliTerm} (ha : InRange N a) :
    InRange N (termAdj a) :=
  ha

private theorem star_coeffComplex (re im : ℚ) :
    star (coeffComplex re im) = coeffComplex re (-im) := by
  unfold coeffComplex
  rw [star_add, star_mul, Complex.star_def, Complex.conj_I, map_ratCast, map_ratCast,
    Rat.cast_neg]
  ring

/-- `evalTerm N` preserves Pauli term multiplication whenever `b.x < 2 ^ N` (or `a.z < 2 ^ N`). -/
theorem evalTerm_mul {N : ℕ} {a b : PauliTerm} (ha : InRange N a) (hb : InRange N b) :
    evalTerm N (wordMul a b) = evalTerm N a * evalTerm N b := by
  unfold evalTerm wordMul
  rw [smul_mul_smul_comm, pauliString_mul, smul_smul, bitsOf_xor, bitsOf_xor]
  rw [← sign_eq_bitSign_of_lt_right hb.1]
  have hprod :
      ((bitsOf N a.x + bitsOf N b.x, bitsOf N a.z + bitsOf N b.z) :
          (Fin N → ZMod 2) × (Fin N → ZMod 2)) =
        (bitsOf N a.x, bitsOf N a.z) + (bitsOf N b.x, bitsOf N b.z) :=
    rfl
  rw [hprod]
  congr 1
  set s : ℚ := sign a.z b.x
  simp only [coeffComplex, Rat.cast_mul, Rat.cast_sub, Rat.cast_add]
  calc
    (s : ℂ) * ((a.re : ℂ) * (b.re : ℂ) - (a.im : ℂ) * (b.im : ℂ)) +
        (s : ℂ) * ((a.re : ℂ) * (b.im : ℂ) + (a.im : ℂ) * (b.re : ℂ)) * Complex.I
      = (s : ℂ) * ((a.re : ℂ) * (b.re : ℂ) + (a.im : ℂ) * (b.im : ℂ) * (Complex.I * Complex.I) +
          ((a.re : ℂ) * (b.im : ℂ) + (a.im : ℂ) * (b.re : ℂ)) * Complex.I) := by
        rw [Complex.I_mul_I]
        ring
    _ = ((a.re : ℂ) + (a.im : ℂ) * Complex.I) * ((b.re : ℂ) + (b.im : ℂ) * Complex.I) *
          (s : ℂ) := by
        ring

private theorem evalPoly_map_wordMul {N : ℕ} {a : PauliTerm} (ha : InRange N a)
    (q : List PauliTerm) (hq : ∀ b ∈ q, InRange N b) :
    evalPoly N (q.map fun b => wordMul a b) = evalTerm N a * evalPoly N q := by
  induction q with
  | nil => simp [evalPoly]
  | cons b rest ih =>
    simp only [evalPoly, List.map_cons, List.sum_cons, mul_add]
    rw [evalTerm_mul ha (hq b (List.mem_cons.mpr (Or.inl rfl)))]
    congr 1
    exact ih fun c hc => hq c (List.mem_cons.mpr (Or.inr hc))

/-- `evalPoly N` is a multiplicative algebra homomorphism into
`Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ`. -/
theorem evalPoly_mul {N : ℕ} (p q : List PauliTerm)
    (hp : ∀ a ∈ p, InRange N a) (hq : ∀ b ∈ q, InRange N b) :
    evalPoly N (polyMul p q) = evalPoly N p * evalPoly N q := by
  induction p with
  | nil => simp [evalPoly, polyMul]
  | cons a rest ih =>
    rw [polyMul, List.flatMap_cons, evalPoly_append, evalPoly_cons, add_mul,
      evalPoly_map_wordMul (hp a (List.mem_cons.mpr (Or.inl rfl))) q hq]
    congr 1
    exact ih fun c hc => hp c (List.mem_cons.mpr (Or.inr hc))

/-- `evalTerm N` is a genuine Hermitian adjoint homomorphism:
`evalTerm N (termAdj a) = (evalTerm N a)ᴴ`. -/
theorem evalTerm_adj {N : ℕ} {a : PauliTerm} (ha : InRange N a) :
    evalTerm N (termAdj a) = (evalTerm N a)ᴴ := by
  unfold evalTerm termAdj
  rw [Matrix.conjTranspose_smul, pauliString_conjTranspose, smul_smul,
    ← sign_eq_bitSign_of_lt_right ha.1, star_coeffComplex]
  congr 1
  simp only [coeffComplex, Rat.cast_mul, Rat.cast_neg]
  ring

/-- `evalPoly N` is a genuine `*-algebra` homomorphism into complex matrices:
`evalPoly N (polyAdj p) = (evalPoly N p)ᴴ`. -/
theorem evalPoly_adj {N : ℕ} (p : List PauliTerm) (hp : ∀ a ∈ p, InRange N a) :
    evalPoly N (polyAdj p) = (evalPoly N p)ᴴ := by
  induction p with
  | nil => simp [evalPoly, polyAdj]
  | cons a rest ih =>
    change evalPoly N (termAdj a :: polyAdj rest) = (evalPoly N (a :: rest))ᴴ
    rw [evalPoly_cons, evalPoly_cons, Matrix.conjTranspose_add,
      evalTerm_adj (hp a (List.mem_cons.mpr (Or.inl rfl))),
      ih fun c hc => hp c (List.mem_cons.mpr (Or.inr hc))]

end AlgebraHomomorphism

section JordanWignerRelations

theorem lower_succ (factor mode : ℕ) :
    lower factor (mode + 1) = lower factor mode + bit factor mode := by
  simp only [lower, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem lower_lt (factor mode : ℕ) : lower factor mode < 2 ^ (3 * mode + factor) := by
  induction mode with
  | zero =>
    simp only [lower, List.range_zero, List.foldl_nil, Nat.mul_zero, Nat.zero_add]
    exact Nat.two_pow_pos factor
  | succ k ih =>
    rw [lower_succ, bit]
    have h1 : lower factor k + 2 ^ (3 * k + factor) < 2 ^ (3 * k + factor + 1) := by
      rw [Nat.pow_succ, Nat.mul_two]
      omega
    exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right Nat.zero_lt_two (by omega))

theorem testBit_lower (factor mode k : ℕ) :
    (lower factor mode).testBit k = true ↔ ∃ j < mode, k = 3 * j + factor := by
  induction mode with
  | zero =>
    simp [lower]
  | succ n ih =>
    rw [lower_succ, bit, Nat.add_comm]
    by_cases hlt : k < 3 * n + factor
    · rw [Nat.testBit_two_pow_add_gt hlt, ih]
      constructor
      · rintro ⟨j, hj, rfl⟩
        exact ⟨j, by omega, rfl⟩
      · rintro ⟨j, hj, hkj⟩
        exact ⟨j, by omega, hkj⟩
    · by_cases heq : k = 3 * n + factor
      · subst heq
        rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (lower_lt factor n)]
        simp only [Bool.not_false, true_iff]
        exact ⟨n, Nat.lt_succ_self n, rfl⟩
      · have hbound : 2 ^ (3 * n + factor) + lower factor n < 2 ^ k := by
          have h1 := lower_lt factor n
          have h2 : 2 ^ (3 * n + factor) + lower factor n < 2 ^ (3 * n + factor + 1) := by
            rw [Nat.pow_succ, Nat.mul_two]
            omega
          exact Nat.lt_of_lt_of_le h2 (Nat.pow_le_pow_right Nat.zero_lt_two (by omega))
        rw [Nat.testBit_lt_two_pow hbound]
        simp only [Bool.false_eq_true, false_iff, not_exists, not_and]
        intro j hj
        omega

private theorem dotProduct_bitsOf_bit {N factor i : ℕ} (hN : 3 * i + factor < N)
    (v : Fin N → ZMod 2) :
    v ⬝ᵥ bitsOf N (bit factor i) = v ⟨3 * i + factor, hN⟩ := by
  unfold dotProduct
  rw [Finset.sum_eq_single ⟨3 * i + factor, hN⟩]
  · simp [bitsOf, bit]
  · intro j _ hj
    have hne : 3 * i + factor ≠ j.val := fun h => hj (Fin.ext h.symm)
    simp [bitsOf, bit, Nat.testBit_two_pow_of_ne hne]
  · intro h
    exact absurd (Finset.mem_univ _) h

private theorem dotProduct_lower_bit_self {N factor i : ℕ} (hN : 3 * i + factor < N) :
    bitsOf N (lower factor i) ⬝ᵥ bitsOf N (bit factor i) = 0 := by
  rw [dotProduct_bitsOf_bit hN]
  simp [bitsOf, Nat.testBit_lt_two_pow (lower_lt factor i)]

private theorem dotProduct_lower_bit_of_lt {N factor i j : ℕ}
    (hij : i < j) (hN : 3 * i + factor < N) :
    bitsOf N (lower factor j) ⬝ᵥ bitsOf N (bit factor i) = 1 := by
  rw [dotProduct_bitsOf_bit hN]
  have hbit : (lower factor j).testBit (3 * i + factor) = true :=
    (testBit_lower factor j (3 * i + factor)).mpr ⟨i, hij, rfl⟩
  simp [bitsOf, hbit]

private theorem dotProduct_lower_bit_of_le {N factor i j : ℕ}
    (hji : j ≤ i) (hN : 3 * i + factor < N) :
    bitsOf N (lower factor j) ⬝ᵥ bitsOf N (bit factor i) = 0 := by
  rw [dotProduct_bitsOf_bit hN]
  have hbit : (lower factor j).testBit (3 * i + factor) = false := by
    cases h : (lower factor j).testBit (3 * i + factor)
    · rfl
    · obtain ⟨r, hr, heq⟩ := (testBit_lower factor j (3 * i + factor)).mp h
      omega
  simp [bitsOf, hbit]

private theorem dotProduct_lower_add_bit_bit {N factor i : ℕ} (hN : 3 * i + factor < N) :
    bitsOf N (lower factor i + bit factor i) ⬝ᵥ bitsOf N (bit factor i) = 1 := by
  rw [dotProduct_bitsOf_bit hN]
  have hbit : (lower factor i + bit factor i).testBit (3 * i + factor) = true := by
    rw [bit, Nat.add_comm, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (lower_lt factor i)]
    rfl
  simp [bitsOf, hbit]

/-- Each Jordan–Wigner Majorana matrix `γᵢ` is Hermitian: `γᵢᴴ = γᵢ`. -/
theorem evalPoly_opMajorana_adj {N i : ℕ} (hN : 3 * i + 2 < N) :
    (evalPoly N (opMajorana i))ᴴ = evalPoly N (opMajorana i) := by
  have hi : 3 * i + 1 < N := by omega
  simp only [evalPoly, opMajorana, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, evalTerm, coeffComplex, Rat.cast_one, Rat.cast_zero, zero_mul, add_zero, one_smul]
  rw [pauliString_conjTranspose, dotProduct_lower_bit_self hi, bitSign_zero, one_smul]

/-- Each Jordan–Wigner Majorana matrix squares to the identity: `γᵢ * γᵢ = 1`. -/
theorem evalPoly_opMajorana_mul_self {N i : ℕ} (hN : 3 * i + 2 < N) :
    evalPoly N (opMajorana i) * evalPoly N (opMajorana i) = 1 := by
  have hi : 3 * i + 1 < N := by omega
  simp only [evalPoly, opMajorana, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, evalTerm, coeffComplex, Rat.cast_one, Rat.cast_zero, zero_mul, add_zero, one_smul]
  rw [pauliString_mul_self, dotProduct_lower_bit_self hi, bitSign_zero, one_smul]

/-- Distinct Jordan–Wigner Majorana matrices anticommute: `γᵢ γⱼ + γⱼ γᵢ = 0` for `i ≠ j`. -/
theorem evalPoly_opMajorana_anticomm {N i j : ℕ}
    (hi : 3 * i + 2 < N) (hj : 3 * j + 2 < N) (hne : i ≠ j) :
    evalPoly N (opMajorana i) * evalPoly N (opMajorana j) +
      evalPoly N (opMajorana j) * evalPoly N (opMajorana i) = 0 := by
  have hi' : 3 * i + 1 < N := by omega
  have hj' : 3 * j + 1 < N := by omega
  simp only [evalPoly, opMajorana, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, evalTerm, coeffComplex, Rat.cast_one, Rat.cast_zero, zero_mul, add_zero, one_smul]
  set vi : (Fin N → ZMod 2) × (Fin N → ZMod 2) := (bitsOf N (bit 1 i), bitsOf N (lower 1 i))
  set vj : (Fin N → ZMod 2) × (Fin N → ZMod 2) := (bitsOf N (bit 1 j), bitsOf N (lower 1 j))
  have hsymp : symplectic vi vj = 1 := by
    unfold symplectic
    rcases Nat.lt_or_gt_of_ne hne with hij | hji
    · rw [dotProduct_lower_bit_of_le (Nat.le_of_lt hij) hj',
        dotProduct_lower_bit_of_lt hij hi', zero_add]
    · rw [dotProduct_lower_bit_of_lt hji hj',
        dotProduct_lower_bit_of_le (Nat.le_of_lt hji) hi', add_zero]
  rw [pauliString_mul_comm vi vj, hsymp,
    bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), neg_one_smul, neg_add_cancel]

/-- The Jordan–Wigner creation and annihilation matrices are genuine Hermitian adjoints:
`(cᵢ†)ᴴ = cᵢ`. -/
theorem evalPoly_opCreate_adj {N i : ℕ} (hN : 3 * i + 2 < N) :
    (evalPoly N (opCreate i))ᴴ = evalPoly N (opDestroy i) := by
  simp only [evalPoly, opCreate, opDestroy, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero, evalTerm, Matrix.conjTranspose_add, Matrix.conjTranspose_smul,
    pauliString_conjTranspose, dotProduct_lower_bit_self hN, dotProduct_lower_add_bit_bit hN,
    bitSign_zero, bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), one_smul, smul_smul,
    mul_one]
  have h1 : star (coeffComplex (1 / 2) 0) = coeffComplex (1 / 2) 0 := by
    rw [star_coeffComplex]
    simp [coeffComplex]
  have h2 : coeffComplex (1 / 2) 0 * (-1) = coeffComplex (-1 / 2) 0 := by
    simp only [coeffComplex, Rat.cast_div, Rat.cast_neg, Rat.cast_one, Rat.cast_ofNat,
      Rat.cast_zero, zero_mul, add_zero]
    ring
  rw [h1, h2]

/-- Dual Hermitian adjoint relation: `cᵢᴴ = cᵢ†`. -/
theorem evalPoly_opDestroy_adj {N i : ℕ} (hN : 3 * i + 2 < N) :
    (evalPoly N (opDestroy i))ᴴ = evalPoly N (opCreate i) := by
  rw [← evalPoly_opCreate_adj hN, Matrix.conjTranspose_conjTranspose]

/-- Canonical anticommutation relation (CAR) on actual complex matrices:
`cᵢ† cᵢ + cᵢ cᵢ† = 1`. -/
theorem evalPoly_car_anticomm {N i : ℕ} (hN : 3 * i + 2 < N) :
    evalPoly N (opCreate i) * evalPoly N (opDestroy i) +
      evalPoly N (opDestroy i) * evalPoly N (opCreate i) = 1 := by
  set x : ℕ := bit 2 i
  set z : ℕ := lower 2 i
  set A : Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ := pauliString ℂ (bitsOf N x, bitsOf N z)
  set B : Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ := pauliString ℂ (bitsOf N x, bitsOf N (z + x))
  have hAA : A * A = 1 := by
    rw [pauliString_mul_self, dotProduct_lower_bit_self hN, bitSign_zero, one_smul]
  have hBB : B * B = -1 := by
    rw [pauliString_mul_self, dotProduct_lower_add_bit_bit hN,
      bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), neg_one_smul]
  set c : ℂ := (2 : ℂ)⁻¹
  have hc_pos : coeffComplex (1 / 2) 0 = c := by
    simp [coeffComplex, c]
  have hc_neg : coeffComplex (-1 / 2) 0 = -c := by
    simp [coeffComplex, neg_div, c]
  have hC : evalPoly N (opCreate i) = c • A + c • B := by
    simp only [evalPoly, opCreate, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero, evalTerm, hc_pos]
    rfl
  have hD : evalPoly N (opDestroy i) = c • A - c • B := by
    simp only [evalPoly, opDestroy, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero, evalTerm, hc_pos, hc_neg, neg_smul, ← sub_eq_add_neg]
    rfl
  rw [hC, hD]
  have hexp :
      (c • A + c • B) * (c • A - c • B) + (c • A - c • B) * (c • A + c • B) =
      (c * c) • (A * A) + (c * c) • (A * A) - (c * c) • (B * B) - (c * c) • (B * B) := by
    simp only [add_mul, mul_add, sub_mul, mul_sub, smul_mul_smul_comm]
    abel
  rw [hexp, hAA, hBB, smul_neg, sub_neg_eq_add, sub_neg_eq_add, ← add_smul, ← add_smul, ← add_smul]
  have hscalar : (c * c + c * c) + c * c + c * c = 1 := by
    have h2 : (2 : ℂ) * c = 1 := mul_inv_cancel₀ two_ne_zero
    calc
      (c * c + c * c) + c * c + c * c = ((2 : ℂ) * c) * ((2 : ℂ) * c) := by ring
      _ = 1 := by rw [h2, mul_one]
  rw [hscalar, one_smul]

/-- Nilpotence of the Jordan–Wigner creation matrix: `cᵢ† * cᵢ† = 0`. -/
theorem evalPoly_opCreate_mul_self {N i : ℕ} (hN : 3 * i + 2 < N) :
    evalPoly N (opCreate i) * evalPoly N (opCreate i) = 0 := by
  set x : ℕ := bit 2 i
  set z : ℕ := lower 2 i
  set A : Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ := pauliString ℂ (bitsOf N x, bitsOf N z)
  set B : Matrix (Fin N → ZMod 2) (Fin N → ZMod 2) ℂ := pauliString ℂ (bitsOf N x, bitsOf N (z + x))
  have hAA : A * A = 1 := by
    rw [pauliString_mul_self, dotProduct_lower_bit_self hN, bitSign_zero, one_smul]
  have hBB : B * B = -1 := by
    rw [pauliString_mul_self, dotProduct_lower_add_bit_bit hN,
      bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), neg_one_smul]
  have hAB : A * B + B * A = 0 := by
    have hsymp : symplectic (bitsOf N x, bitsOf N z) (bitsOf N x, bitsOf N (z + x)) = 1 := by
      unfold symplectic
      rw [dotProduct_lower_bit_self hN, dotProduct_lower_add_bit_bit hN, zero_add]
    rw [pauliString_mul_comm, hsymp,
      bitSign_of_ne_zero (show (1 : ZMod 2) ≠ 0 by decide), neg_one_smul, neg_add_cancel]
  have hc_pos : coeffComplex (1 / 2) 0 = (2 : ℂ)⁻¹ := by
    simp [coeffComplex]
  have hC : evalPoly N (opCreate i) = (2 : ℂ)⁻¹ • A + (2 : ℂ)⁻¹ • B := by
    simp only [evalPoly, opCreate, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      add_zero, evalTerm, hc_pos]
    rfl
  rw [hC]
  calc
    ((2 : ℂ)⁻¹ • A + (2 : ℂ)⁻¹ • B) * ((2 : ℂ)⁻¹ • A + (2 : ℂ)⁻¹ • B)
      = ((2 : ℂ)⁻¹ * (2 : ℂ)⁻¹) • (A * A + B * B) +
          ((2 : ℂ)⁻¹ * (2 : ℂ)⁻¹) • (A * B + B * A) := by
        simp only [add_mul, mul_add, smul_mul_smul_comm, smul_add]
        abel
    _ = 0 := by
        rw [hAA, hBB, hAB, add_neg_cancel, smul_zero, add_zero]

/-- Nilpotence of the Jordan–Wigner annihilation matrix: `cᵢ * cᵢ = 0`. -/
theorem evalPoly_opDestroy_mul_self {N i : ℕ} (hN : 3 * i + 2 < N) :
    evalPoly N (opDestroy i) * evalPoly N (opDestroy i) = 0 := by
  have h := congrArg Matrix.conjTranspose (evalPoly_opCreate_mul_self hN)
  simpa [Matrix.conjTranspose_mul, evalPoly_opCreate_adj hN] using h

end JordanWignerRelations

section HilbertMatrixModel

/-- Decode a binary qubit basis vector `Fin N → ZMod 2` into its natural-number index `< 2 ^ N`. -/
def natOfBits {N : ℕ} (v : Fin N → ZMod 2) : ℕ :=
  ∑ j : Fin N, if v j = 1 then 2 ^ j.val else 0

theorem natOfBits_lt {N : ℕ} (v : Fin N → ZMod 2) : natOfBits v < 2 ^ N := by
  induction N with
  | zero => simp [natOfBits]
  | succ k ih =>
    unfold natOfBits
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    have hlt : (∑ i : Fin k, if v i.castSucc = 1 then 2 ^ i.val else 0) < 2 ^ k :=
      ih (fun i => v i.castSucc)
    rw [Nat.pow_succ, Nat.mul_two]
    split_ifs <;> omega

theorem testBit_natOfBits {N : ℕ} (v : Fin N → ZMod 2) (k : ℕ) :
    (natOfBits v).testBit k = if hk : k < N then decide (v ⟨k, hk⟩ = 1) else false := by
  induction N with
  | zero => simp [natOfBits]
  | succ n ih =>
    unfold natOfBits
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    set lo : ℕ := ∑ i : Fin n, if v i.castSucc = 1 then 2 ^ i.val else 0
    have hlo_lt : lo < 2 ^ n := natOfBits_lt (fun i => v i.castSucc)
    have hlo_bit :
        lo.testBit k = if hk : k < n then decide (v ⟨k, Nat.lt_succ_of_lt hk⟩ = 1) else false :=
      ih (fun i => v i.castSucc)
    by_cases hlast : v (Fin.last n) = 1
    · rw [if_pos hlast, Nat.add_comm]
      by_cases hlt : k < n
      · rw [Nat.testBit_two_pow_add_gt hlt, hlo_bit, dif_pos hlt, dif_pos (Nat.lt_succ_of_lt hlt)]
      · by_cases heq : k = n
        · subst heq
          rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow hlo_lt,
            dif_pos (Nat.lt_succ_self k)]
          have hfl : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
          rw [hfl, hlast]
          rfl
        · have hgt : 2 ^ n + lo < 2 ^ k := by
            have h1 : 2 ^ n + lo < 2 ^ (n + 1) := by rw [Nat.pow_succ, Nat.mul_two]; omega
            exact Nat.lt_of_lt_of_le h1 (Nat.pow_le_pow_right Nat.zero_lt_two (by omega))
          rw [Nat.testBit_lt_two_pow hgt, dif_neg (by omega)]
    · rw [if_neg hlast, Nat.add_zero, hlo_bit]
      by_cases hlt : k < n
      · rw [dif_pos hlt, dif_pos (Nat.lt_succ_of_lt hlt)]
      · by_cases heq : k = n
        · subst heq
          rw [dif_neg hlt, dif_pos (Nat.lt_succ_self k)]
          have hfl : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
          rw [hfl]
          exact (decide_eq_false hlast).symm
        · rw [dif_neg hlt, dif_neg (by omega)]

theorem bitsOf_natOfBits {N : ℕ} (v : Fin N → ZMod 2) :
    bitsOf N (natOfBits v) = v := by
  funext j
  simp only [bitsOf, testBit_natOfBits, dif_pos j.isLt, Fin.eta]
  rcases zmod_two_eq_zero_or_one (v j) with h | h
  · rw [h]; decide
  · rw [h]; decide

theorem natOfBits_bitsOf {N n : ℕ} (hn : n < 2 ^ N) :
    natOfBits (bitsOf N n) = n := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [testBit_natOfBits]
  by_cases hk : k < N
  · rw [dif_pos hk]
    simp only [bitsOf]
    rcases Bool.eq_false_or_eq_true (n.testBit k) with h | h <;> simp [h]
  · rw [dif_neg hk]
    have hlt : n < 2 ^ k :=
      Nat.lt_of_lt_of_le hn (Nat.pow_le_pow_right Nat.zero_lt_two (by omega))
    exact (Nat.testBit_lt_two_pow hlt).symm

/-- Canonical binary bijection between `N`-qubit computational-basis bitstrings and `Fin (2 ^ N)`. -/
def bitsEquiv (N : ℕ) : (Fin N → ZMod 2) ≃ Fin (2 ^ N) where
  toFun v := ⟨natOfBits v, natOfBits_lt v⟩
  invFun k := bitsOf N k.val
  left_inv := bitsOf_natOfBits
  right_inv k := Fin.ext (natOfBits_bitsOf k.isLt)

/-- Concrete complex matrix denotation of a Pauli polynomial in
`Matrix (Fin (2 ^ N)) (Fin (2 ^ N)) ℂ`. -/
noncomputable def evalMatrix (N : ℕ) (p : List PauliTerm) :
    Matrix (Fin (2 ^ N)) (Fin (2 ^ N)) ℂ :=
  Matrix.reindex (bitsEquiv N) (bitsEquiv N) (evalPoly N p)

theorem evalMatrix_nil (N : ℕ) : evalMatrix N [] = 0 := by
  ext r s
  simp [evalMatrix, evalPoly]

theorem evalMatrix_append (N : ℕ) (p q : List PauliTerm) :
    evalMatrix N (p ++ q) = evalMatrix N p + evalMatrix N q := by
  ext r s
  simp [evalMatrix, evalPoly_append]

theorem evalMatrix_mul {N : ℕ} (p q : List PauliTerm)
    (hp : ∀ a ∈ p, InRange N a) (hq : ∀ b ∈ q, InRange N b) :
    evalMatrix N (polyMul p q) = evalMatrix N p * evalMatrix N q := by
  unfold evalMatrix
  rw [evalPoly_mul p q hp hq, Matrix.reindex_apply, Matrix.reindex_apply, Matrix.reindex_apply,
    Matrix.submatrix_mul_equiv]

theorem evalMatrix_adj {N : ℕ} (p : List PauliTerm) (hp : ∀ a ∈ p, InRange N a) :
    evalMatrix N (polyAdj p) = (evalMatrix N p)ᴴ := by
  unfold evalMatrix
  rw [evalPoly_adj p hp, Matrix.conjTranspose_reindex]

/-- Componentwise Gaussian-rational addition matching `RealizeCheck.Basis.add`. -/
def ketAdd (u v : ℚ × ℚ) : ℚ × ℚ :=
  (u.1 + v.1, u.2 + v.2)

/-- Single Pauli term action on computational-basis test functions, matching
`RealizeCheck.Basis.atom`. -/
def ketActTerm (t : PauliTerm) (v : ℕ → ℚ × ℚ) (n : ℕ) : ℚ × ℚ :=
  let r := sign t.z n * t.re
  let i := sign t.z n * t.im
  let (a, b) := v (n ^^^ t.x)
  (r * a - i * b, r * b + i * a)

/-- Polynomial action on computational-basis test functions, matching `RealizeCheck.Basis.poly`. -/
def ketActPoly (p : List PauliTerm) (v : ℕ → ℚ × ℚ) (n : ℕ) : ℚ × ℚ :=
  match p with
  | [] => (0, 0)
  | t :: ts => ketAdd (ketActTerm t v n) (ketActPoly ts v n)

/-- Computational-basis indicator vector `δ_r`. -/
def basisKet (r : ℕ) : ℕ → ℚ × ℚ :=
  fun m => if m = r then (1, 0) else (0, 0)

private theorem bitsOf_eq_add_iff {N : ℕ} {x : ℕ} (hx : x < 2 ^ N) (r s : Fin (2 ^ N)) :
    bitsOf N r.val = bitsOf N s.val + bitsOf N x ↔ s.val ^^^ x = r.val := by
  rw [← bitsOf_xor]
  have hlt : s.val ^^^ x < 2 ^ N := Nat.xor_lt_two_pow s.isLt hx
  constructor
  · intro h
    have h1 := congrArg natOfBits h
    rw [natOfBits_bitsOf r.isLt, natOfBits_bitsOf hlt] at h1
    exact h1.symm
  · intro h
    rw [h]

private theorem evalTerm_apply_eq_ketActTerm {N : ℕ} {t : PauliTerm} (ht : InRange N t)
    (r s : Fin (2 ^ N)) :
    evalTerm N t (bitsOf N r.val) (bitsOf N s.val) =
      coeffComplex (ketActTerm t (basisKet r.val) s.val).1
        (ketActTerm t (basisKet r.val) s.val).2 := by
  unfold evalTerm pauliString ketActTerm basisKet
  simp only [Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
  by_cases h : s.val ^^^ t.x = r.val
  · have h1 : bitsOf N r.val = bitsOf N s.val + bitsOf N t.x := (bitsOf_eq_add_iff ht.1 r s).mpr h
    rw [if_pos h1, if_pos h, ← sign_eq_bitSign_of_lt_right s.isLt]
    simp only [coeffComplex, Rat.cast_sub, Rat.cast_add, Rat.cast_mul, Rat.cast_one,
      Rat.cast_zero]
    ring
  · have h1 : bitsOf N r.val ≠ bitsOf N s.val + bitsOf N t.x := mt (bitsOf_eq_add_iff ht.1 r s).mp h
    rw [if_neg h1, if_neg h]
    simp [coeffComplex]

theorem evalMatrix_apply_eq_ketActPoly {N : ℕ} {p : List PauliTerm}
    (hp : ∀ t ∈ p, InRange N t) (r s : Fin (2 ^ N)) :
    evalMatrix N p r s =
      coeffComplex (ketActPoly p (basisKet r.val) s.val).1
        (ketActPoly p (basisKet r.val) s.val).2 := by
  induction p with
  | nil =>
    simp [evalMatrix, evalPoly, ketActPoly, coeffComplex]
  | cons t rest ih =>
    have ht : InRange N t := hp t (List.mem_cons.mpr (Or.inl rfl))
    have hrest : ∀ u ∈ rest, InRange N u := fun u hu =>
      hp u (List.mem_cons.mpr (Or.inr hu))
    have hcons : evalMatrix N (t :: rest) r s =
        evalTerm N t (bitsOf N r.val) (bitsOf N s.val) + evalMatrix N rest r s := by
      simp [evalMatrix, evalPoly_cons, bitsEquiv]
    rw [hcons, evalTerm_apply_eq_ketActTerm ht r s, ih hrest]
    simp only [ketActPoly, ketAdd, coeffComplex, Rat.cast_add]
    ring

/-- Pauli expression syntax tree matching `RealizeCheck.Expr`. -/
inductive PauliExpr where
  | leaf (v : List PauliTerm)
  | sum (l r : PauliExpr)
  | prod (l r : PauliExpr)
  | star (a : PauliExpr)

/-- Expand a `PauliExpr` into a flat Pauli polynomial via `polyMul` and `polyAdj`. -/
def PauliExpr.expand : PauliExpr → List PauliTerm
  | .leaf v => v
  | .sum a b => a.expand ++ b.expand
  | .prod a b => polyMul a.expand b.expand
  | .star a => polyAdj a.expand

/-- Decidable check that every Pauli bitmask in `e` lies inside an `N`-qubit register. -/
def PauliExpr.inRangeBool (N : ℕ) : PauliExpr → Bool
  | .leaf v => v.all fun t => decide (t.x < 2 ^ N) && decide (t.z < 2 ^ N)
  | .sum a b => a.inRangeBool N && b.inRangeBool N
  | .prod a b => a.inRangeBool N && b.inRangeBool N
  | .star a => a.inRangeBool N

/-- Concrete `N`-qubit complex matrix evaluation of a `PauliExpr` in
`Matrix (Fin (2 ^ N)) (Fin (2 ^ N)) ℂ`. -/
noncomputable def hilbertEval (N : ℕ) : PauliExpr → Matrix (Fin (2 ^ N)) (Fin (2 ^ N)) ℂ
  | .leaf v => evalMatrix N v
  | .sum a b => hilbertEval N a + hilbertEval N b
  | .prod a b => hilbertEval N a * hilbertEval N b
  | .star a => (hilbertEval N a)ᴴ

theorem inRange_expand {N : ℕ} {e : PauliExpr} (he : e.inRangeBool N = true) :
    ∀ t ∈ e.expand, InRange N t := by
  induction e with
  | leaf v =>
    simp only [PauliExpr.inRangeBool, List.all_eq_true, Bool.and_eq_true,
      decide_eq_true_eq] at he
    intro t ht
    exact he t ht
  | sum a b iha ihb =>
    simp only [PauliExpr.inRangeBool, Bool.and_eq_true] at he
    intro t ht
    rcases List.mem_append.mp ht with ha | hb
    · exact iha he.1 t ha
    · exact ihb he.2 t hb
  | prod a b iha ihb =>
    simp only [PauliExpr.inRangeBool, Bool.and_eq_true] at he
    intro t ht
    unfold PauliExpr.expand polyMul at ht
    rcases List.mem_flatMap.mp ht with ⟨x, hx, hxt⟩
    rcases List.mem_map.mp hxt with ⟨y, hy, rfl⟩
    exact inRange_wordMul (iha he.1 x hx) (ihb he.2 y hy)
  | star a ih =>
    intro t ht
    unfold PauliExpr.expand polyAdj at ht
    rcases List.mem_map.mp ht with ⟨x, hx, rfl⟩
    exact inRange_termAdj (ih he x hx)

theorem hilbertEval_eq_evalMatrix_expand {N : ℕ} {e : PauliExpr} (he : e.inRangeBool N = true) :
    hilbertEval N e = evalMatrix N e.expand := by
  induction e with
  | leaf v => rfl
  | sum a b iha ihb =>
    simp only [PauliExpr.inRangeBool, Bool.and_eq_true] at he
    simp only [hilbertEval, PauliExpr.expand, evalMatrix_append, iha he.1, ihb he.2]
  | prod a b iha ihb =>
    simp only [PauliExpr.inRangeBool, Bool.and_eq_true] at he
    simp only [hilbertEval, PauliExpr.expand, iha he.1, ihb he.2]
    exact (evalMatrix_mul a.expand b.expand (inRange_expand he.1) (inRange_expand he.2)).symm
  | star a ih =>
    simp only [hilbertEval, PauliExpr.expand, ih he]
    exact (evalMatrix_adj a.expand (inRange_expand he)).symm

/-- Concrete `k`-qubit Hilbert-space `*-algebra` realization on
`Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℂ`. -/
structure HilbertModel (k : ℕ) where
  eval : PauliExpr → Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℂ
  eval_sum : ∀ a b, eval (.sum a b) = eval a + eval b
  eval_prod : ∀ a b, eval (.prod a b) = eval a * eval b
  eval_star : ∀ a, eval (.star a) = (eval a)ᴴ

/-- The concrete `k`-qubit complex matrix model `Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℂ`. -/
noncomputable def hilbertModel (k : ℕ) : HilbertModel k where
  eval := hilbertEval k
  eval_sum _ _ := rfl
  eval_prod _ _ := rfl
  eval_star _ := rfl

/-- **Hilbert-space soundness theorem**: any Pauli-expression identity verified on
computational-basis kets within `k` qubits holds as an actual complex matrix identity in
`Matrix (Fin (2 ^ k)) (Fin (2 ^ k)) ℂ`. -/
theorem hilbertModel_sound {k : ℕ} {a b : PauliExpr}
    (ha : a.inRangeBool k = true) (hb : b.inRangeBool k = true)
    (hket : ∀ r s : Fin (2 ^ k),
      ketActPoly a.expand (basisKet r.val) s.val =
        ketActPoly b.expand (basisKet r.val) s.val) :
    (hilbertModel k).eval a = (hilbertModel k).eval b := by
  change hilbertEval k a = hilbertEval k b
  rw [hilbertEval_eq_evalMatrix_expand ha, hilbertEval_eq_evalMatrix_expand hb]
  ext r s
  rw [evalMatrix_apply_eq_ketActPoly (inRange_expand ha) r s,
    evalMatrix_apply_eq_ketActPoly (inRange_expand hb) r s, hket r s]

end HilbertMatrixModel

end WeylLib.RealizeBridge
