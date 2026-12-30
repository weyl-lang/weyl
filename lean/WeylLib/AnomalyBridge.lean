import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Group.MinimalAxioms
import Mathlib.Algebra.Group.Subgroup.ZPowers.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Algebra.Module.NatInt
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Rat.Cast.CharZero
import Mathlib.GroupTheory.QuotientGroup.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
# Algebraic bridge for finite-group anomaly certificates

This module establishes the general mathematical foundations backing the finite
bar-complex checkers (`TwistCheck.lean` and `AnomalyCheck.lean`):

1. **Finite group realization**: Any multiplication table on `Fin n` satisfying the
   `Twist.group` axioms (identity `0`, associativity, and right inverses) yields an
   actual Mathlib `Group (Fin n)` instance (`groupOfTable`), and table homomorphisms
   yield Mathlib `MonoidHom`s (`GroupTable.hom`).
2. **Normalized bar complex over `ℚ / ℤ` (and arbitrary `AddCommGroup A`)**: Defines
   the face maps `face`, bar differential `delta`, normalization `Normalized`, cocycles
   `IsCocycle`, and normalized coboundary equivalence `Cohomologous` with coefficients
   in any `AddCommGroup A`, in particular `QModZ := ℚ ⧸ AddSubgroup.zmultiples (1 : ℚ)`
   (allowing arbitrary denominators).
3. **Integral-chain detection theorem**: If an integral `(k + 1)`-chain `c` has
   vanishing boundary on all non-degenerate `k`-words (`IsNormalizedCycle c`), then
   `⟨c, δη⟩ = 0` for *every* normalized `k`-cochain `η : (Fin k → G) → A` (regardless
   of denominator). Consequently, a nonzero pairing `⟨c, ω⟩ ≠ 0` in `ℚ / ℤ` (in
   particular `S % den ≠ 0` for an integer table of denominator `den > 0`) rules out
   *every* normalized coboundary of *any* denominator.
4. **Cocycle pullback naturality**: Pulling back along any `MonoidHom` preserves
   normalization, commutes with `delta`, preserves normalized cocycles, and preserves
   coboundary equivalence.
-/

namespace WeylLib.AnomalyBridge

section GroupRealization

/-- A finite multiplication table on `Fin n` satisfying the `Twist.group` axioms:
nonempty carrier (`0 < n`), associativity, right identity `0`, and right inverses. -/
structure GroupTable (n : ℕ) where
  pos : 0 < n
  mul : Fin n → Fin n → Fin n
  assoc : ∀ a b c : Fin n, mul (mul a b) c = mul a (mul b c)
  mul_one : ∀ a : Fin n, mul a ⟨0, pos⟩ = a
  right_inv : ∀ a : Fin n, ∃ b : Fin n, mul a b = ⟨0, pos⟩

/-- Construct a Mathlib `Group (Fin n)` instance from a multiplication table satisfying
identity `0`, associativity, and right inverses. -/
noncomputable def groupOfTable {n : ℕ} (hn : 0 < n) (mul : Fin n → Fin n → Fin n)
    (assoc : ∀ a b c : Fin n, mul (mul a b) c = mul a (mul b c))
    (mul_one : ∀ a : Fin n, mul a ⟨0, hn⟩ = a)
    (right_inv : ∀ a : Fin n, ∃ b : Fin n, mul a b = ⟨0, hn⟩) : Group (Fin n) :=
  @Group.ofRightAxioms (Fin n)
    ⟨mul⟩
    ⟨fun a => Classical.choose (right_inv a)⟩
    ⟨⟨0, hn⟩⟩
    assoc
    mul_one
    (fun a => Classical.choose_spec (right_inv a))

/-- The Mathlib `Group (Fin n)` instance associated to a `GroupTable n`. -/
noncomputable def GroupTable.toGroup {n : ℕ} (T : GroupTable n) : Group (Fin n) :=
  groupOfTable T.pos T.mul T.assoc T.mul_one T.right_inv

/-- Distinct carrier type for a `GroupTable n`, carrying an unambiguous `Group` instance
even when two distinct group tables share the same order `n`. -/
structure GroupTable.Carrier {n : ℕ} (T : GroupTable n) where
  val : Fin n
  deriving DecidableEq

/-- Equivalence between `Fin n` and `T.Carrier`. -/
def GroupTable.carrierEquiv {n : ℕ} (T : GroupTable n) : Fin n ≃ T.Carrier where
  toFun := GroupTable.Carrier.mk
  invFun := GroupTable.Carrier.val
  left_inv _ := rfl
  right_inv _ := rfl

instance GroupTable.instFintypeCarrier {n : ℕ} (T : GroupTable n) : Fintype T.Carrier :=
  Fintype.ofEquiv (Fin n) T.carrierEquiv

noncomputable instance GroupTable.instGroupCarrier {n : ℕ} (T : GroupTable n) :
    Group T.Carrier :=
  @Group.ofRightAxioms T.Carrier
    ⟨fun a b => ⟨T.mul a.val b.val⟩⟩
    ⟨fun a => ⟨Classical.choose (T.right_inv a.val)⟩⟩
    ⟨GroupTable.Carrier.mk ⟨0, T.pos⟩⟩
    (fun a b c => congrArg GroupTable.Carrier.mk (T.assoc a.val b.val c.val))
    (fun a => congrArg GroupTable.Carrier.mk (T.mul_one a.val))
    (fun a => congrArg GroupTable.Carrier.mk (Classical.choose_spec (T.right_inv a.val)))

/-- Realize a map between group tables preserving `0` and multiplication as a `MonoidHom`. -/
noncomputable def GroupTable.hom {n₁ n₂ : ℕ} (T₁ : GroupTable n₁) (T₂ : GroupTable n₂)
    (φ : Fin n₁ → Fin n₂)
    (h_one : φ ⟨0, T₁.pos⟩ = ⟨0, T₂.pos⟩)
    (h_mul : ∀ x y : Fin n₁, φ (T₁.mul x y) = T₂.mul (φ x) (φ y)) :
    T₁.Carrier →* T₂.Carrier where
  toFun a := ⟨φ a.val⟩
  map_one' := congrArg GroupTable.Carrier.mk h_one
  map_mul' a b := congrArg GroupTable.Carrier.mk (h_mul a.val b.val)

end GroupRealization

section BarComplex

/-- Alternating sign `(-1)^j` of the `j`-th face in the bar differential. -/
def barSign (j : ℕ) : ℤ := (-1 : ℤ) ^ j

/-- The `j`-th bar face map sending a `(k + 1)`-tuple to a `k`-tuple:
- `j = 0` drops the first entry;
- `1 ≤ j ≤ k` multiplies adjacent entries `j - 1` and `j`;
- `j = k + 1` drops the last entry. -/
def face {G : Type*} [Mul G] {k : ℕ} (j : Fin (k + 2)) (w : Fin (k + 1) → G) : Fin k → G :=
  fun i =>
    if i.val + 1 < j.val then w i.castSucc
    else if i.val + 1 = j.val then w i.castSucc * w i.succ
    else w i.succ

/-- The bar coboundary `δη` of a `k`-cochain `η : (Fin k → G) → A`. -/
def delta {G A : Type*} [Mul G] [AddCommGroup A] {k : ℕ}
    (η : (Fin k → G) → A) (w : Fin (k + 1) → G) : A :=
  ∑ j : Fin (k + 2), barSign j.val • η (face j w)

/-- A `k`-cochain is normalized if it vanishes on every degenerate word (containing `1`). -/
def Normalized {G A : Type*} [One G] [Zero A] {k : ℕ} (η : (Fin k → G) → A) : Prop :=
  ∀ w : Fin k → G, (∃ i : Fin k, w i = 1) → η w = 0

/-- A `k`-cochain is a cocycle if its bar differential vanishes identically. -/
def IsCocycle {G A : Type*} [Mul G] [AddCommGroup A] {k : ℕ} (ω : (Fin k → G) → A) : Prop :=
  ∀ w : Fin (k + 1) → G, delta ω w = 0

/-- A normalized cocycle in the bar complex. -/
def IsNormalizedCocycle {G A : Type*} [MulOneClass G] [AddCommGroup A] {k : ℕ}
    (ω : (Fin k → G) → A) : Prop :=
  Normalized ω ∧ IsCocycle ω

/-- A `(k + 1)`-cochain is a normalized coboundary if it equals `δη` for some normalized
`k`-cochain `η : (Fin k → G) → A`. -/
def IsNormalizedCoboundary {G A : Type*} [MulOneClass G] [AddCommGroup A] {k : ℕ}
    (ω : (Fin (k + 1) → G) → A) : Prop :=
  ∃ η : (Fin k → G) → A, Normalized η ∧ ∀ w : Fin (k + 1) → G, ω w = delta η w

/-- Two `(k + 1)`-cochains are cohomologous in the normalized bar complex if their difference
is the bar coboundary of some normalized `k`-cochain. -/
def Cohomologous {G A : Type*} [MulOneClass G] [AddCommGroup A] {k : ℕ}
    (ω₁ ω₂ : (Fin (k + 1) → G) → A) : Prop :=
  ∃ η : (Fin k → G) → A, Normalized η ∧ ∀ w : Fin (k + 1) → G, ω₁ w - ω₂ w = delta η w

end BarComplex

section IntegralChainDetection

/-- An integral `d`-chain, represented as a list of `(word, multiplicity)` pairs. -/
abbrev IntegralChain (G : Type*) (d : ℕ) := List ((Fin d → G) × ℤ)

/-- Pairing of an integral `d`-chain with a `d`-cochain valued in an `AddCommGroup A`. -/
def pair {G A : Type*} [AddCommGroup A] {d : ℕ}
    (c : IntegralChain G d) (ω : (Fin d → G) → A) : A :=
  (c.map fun term => term.2 • ω term.1).sum

/-- The indicator basis `k`-cochain of a single word `u`. -/
def basisCochain {G : Type*} [DecidableEq G] {k : ℕ} (u : Fin k → G) : (Fin k → G) → ℤ :=
  fun v => if v = u then 1 else 0

/-- The boundary coefficient of an integral `(k + 1)`-chain at a `k`-word `u`, computed by
evaluating `c` against `δ(basisCochain u)` (matching `boundaryCoeff` in `AnomalyCheck.lean`). -/
def boundaryCoeff {G : Type*} [Mul G] [DecidableEq G] {k : ℕ}
    (c : IntegralChain G (k + 1)) (u : Fin k → G) : ℤ :=
  pair c (delta (basisCochain u))

/-- An integral `(k + 1)`-chain is a cycle in the normalized bar complex when its boundary
coefficient vanishes on every non-degenerate `k`-word. -/
def IsNormalizedCycle {G : Type*} [MulOneClass G] [DecidableEq G] {k : ℕ}
    (c : IntegralChain G (k + 1)) : Prop :=
  ∀ u : Fin k → G, (∀ i : Fin k, u i ≠ 1) → boundaryCoeff c u = 0

/-- Expand `δη(w)` in the basis of indicator cochains `basisCochain u`. -/
theorem delta_eq_sum_basis {G A : Type*} [Mul G] [Fintype G] [DecidableEq G] [AddCommGroup A]
    {k : ℕ} (η : (Fin k → G) → A) (w : Fin (k + 1) → G) :
    delta η w = ∑ u : Fin k → G, delta (basisCochain u) w • η u := by
  unfold delta
  have step (j : Fin (k + 2)) :
      barSign j.val • η (face j w) =
        ∑ u : Fin k → G, (barSign j.val • basisCochain u (face j w)) • η u := by
    rw [Finset.sum_eq_single (face j w)]
    · simp [basisCochain]
    · intro u _ hu
      simp [basisCochain, hu.symm]
    · intro h
      exact absurd (Finset.mem_univ _) h
  calc
    ∑ j : Fin (k + 2), barSign j.val • η (face j w)
      = ∑ j : Fin (k + 2), ∑ u : Fin k → G, (barSign j.val • basisCochain u (face j w)) • η u :=
        Finset.sum_congr rfl fun j _ => step j
    _ = ∑ u : Fin k → G, ∑ j : Fin (k + 2), (barSign j.val • basisCochain u (face j w)) • η u :=
        Finset.sum_comm
    _ = ∑ u : Fin k → G, (∑ j : Fin (k + 2), barSign j.val • basisCochain u (face j w)) • η u :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_smul.symm

/-- Adjointness of the chain-cochain pairing with respect to the bar differential:
`⟨c, δη⟩ = ∑_u (∂c)_u • η(u)` for any chain `c` and any `A`-valued cochain `η`. -/
theorem pair_delta {G A : Type*} [Mul G] [Fintype G] [DecidableEq G] [AddCommGroup A]
    {k : ℕ} (c : IntegralChain G (k + 1)) (η : (Fin k → G) → A) :
    pair c (delta η) = ∑ u : Fin k → G, boundaryCoeff c u • η u := by
  induction c with
  | nil => simp [pair, boundaryCoeff]
  | cons term rest ih =>
    rcases term with ⟨w, m⟩
    simp only [pair, List.map_cons, List.sum_cons, boundaryCoeff] at ih ⊢
    rw [ih, delta_eq_sum_basis, Finset.smul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [add_smul, Int.zsmul_eq_mul, mul_smul]

/-- **Integral-chain detection theorem (coboundary vanishing)**: if `c` is a normalized
integral cycle, then `⟨c, δη⟩ = 0` for *every* normalized `k`-cochain `η : (Fin k → G) → A`. -/
theorem pair_delta_eq_zero {G A : Type*} [MulOneClass G] [Fintype G] [DecidableEq G]
    [AddCommGroup A] {k : ℕ} {c : IntegralChain G (k + 1)} (hc : IsNormalizedCycle c)
    {η : (Fin k → G) → A} (hη : Normalized η) :
    pair c (delta η) = 0 := by
  rw [pair_delta]
  refine Finset.sum_eq_zero fun u _ => ?_
  by_cases hdeg : ∃ i : Fin k, u i = 1
  · rw [hη u hdeg, smul_zero]
  · rw [hc u (fun i hi => hdeg ⟨i, hi⟩), zero_smul]

/-- **Integral-chain detection theorem (nontriviality)**: if `c` is a normalized cycle and
`⟨c, ω⟩ ≠ 0` in `A`, then `ω` is not the coboundary of *any* normalized `k`-cochain. -/
theorem not_coboundary_of_pair_ne_zero {G A : Type*} [MulOneClass G] [Fintype G] [DecidableEq G]
    [AddCommGroup A] {k : ℕ} {c : IntegralChain G (k + 1)} (hc : IsNormalizedCycle c)
    {ω : (Fin (k + 1) → G) → A} (hne : pair c ω ≠ 0) :
    ¬ IsNormalizedCoboundary ω := by
  rintro ⟨η, hη, hω⟩
  apply hne
  have hfun : ω = delta η := funext hω
  rw [hfun]
  exact pair_delta_eq_zero hc hη

theorem pair_sub {G A : Type*} [AddCommGroup A] {d : ℕ}
    (c : IntegralChain G d) (ω₁ ω₂ : (Fin d → G) → A) :
    pair c (fun w => ω₁ w - ω₂ w) = pair c ω₁ - pair c ω₂ := by
  induction c with
  | nil => simp [pair]
  | cons term rest ih =>
    simp only [pair, List.map_cons, List.sum_cons] at ih ⊢
    rw [smul_sub, ih]
    abel

/-- Pairing with a normalized integral cycle is invariant on normalized cohomology classes. -/
theorem pair_eq_of_cohomologous {G A : Type*} [MulOneClass G] [Fintype G] [DecidableEq G]
    [AddCommGroup A] {k : ℕ} {c : IntegralChain G (k + 1)} (hc : IsNormalizedCycle c)
    {ω₁ ω₂ : (Fin (k + 1) → G) → A} (h : Cohomologous ω₁ ω₂) :
    pair c ω₁ = pair c ω₂ := by
  rcases h with ⟨η, hη, hdiff⟩
  have hzero : pair c ω₁ - pair c ω₂ = 0 := by
    rw [← pair_sub]
    have hfun : (fun w => ω₁ w - ω₂ w) = delta η := funext hdiff
    rw [hfun]
    exact pair_delta_eq_zero hc hη
  exact sub_eq_zero.mp hzero

end IntegralChainDetection

section RationalCircle

/-- The rational circle `ℚ / ℤ`, accommodating cochains of arbitrary denominator. -/
abbrev QModZ := ℚ ⧸ AddSubgroup.zmultiples (1 : ℚ)

/-- Interpret an integer-valued table `val` with common denominator `den` as a `ℚ / ℤ`-valued
cochain `w ↦ (val w / den) mod 1`. -/
def ofIntTable {G : Type*} {d : ℕ} (den : ℕ) (val : (Fin d → G) → ℤ) :
    (Fin d → G) → QModZ :=
  fun w => QuotientAddGroup.mk ((val w : ℚ) / (den : ℚ))

theorem foldl_add_eq_sum {α : Type*} (l : List α) (f : α → ℤ) (init : ℤ) :
    l.foldl (fun s a => s + f a) init = init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons a l ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    omega

theorem pair_ofIntTable {G : Type*} {d : ℕ} (den : ℕ) (val : (Fin d → G) → ℤ)
    (c : IntegralChain G d) :
    pair c (ofIntTable den val) =
      QuotientAddGroup.mk (((c.map fun term => term.2 * val term.1).sum : ℤ) / (den : ℚ)) := by
  induction c with
  | nil =>
    simp only [pair, List.map_nil, List.sum_nil, Int.cast_zero, zero_div]
    rfl
  | cons term rest ih =>
    rcases term with ⟨w, m⟩
    simp only [pair, List.map_cons, List.sum_cons, ofIntTable] at ih ⊢
    rw [ih, ← QuotientAddGroup.mk_zsmul, ← QuotientAddGroup.mk_add]
    congr 1
    rw [zsmul_eq_mul, Int.cast_add, Int.cast_mul, add_div, mul_div_assoc]

theorem mk_int_div_eq_zero_iff {S : ℤ} {den : ℕ} (hden : 0 < den) :
    (QuotientAddGroup.mk ((S : ℚ) / (den : ℚ)) : QModZ) = 0 ↔ S % (den : ℤ) = 0 := by
  rw [QuotientAddGroup.eq_zero_iff, AddSubgroup.mem_zmultiples_iff, ← Int.dvd_iff_emod_eq_zero]
  have hdenQ : (den : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hden)
  constructor
  · rintro ⟨q, hq⟩
    rw [zsmul_eq_mul, mul_one, eq_div_iff hdenQ] at hq
    refine ⟨q, ?_⟩
    have hmul : (S : ℚ) = (((den : ℤ) * q : ℤ) : ℚ) := by
      rw [Int.cast_mul, Int.cast_natCast, mul_comm]
      exact hq.symm
    exact Int.cast_injective hmul
  · rintro ⟨q, hq⟩
    refine ⟨q, ?_⟩
    rw [zsmul_eq_mul, mul_one, eq_div_iff hdenQ, hq, Int.cast_mul, Int.cast_natCast, mul_comm]

/-- **Soundness of `Twist.detects` over `ℚ / ℤ`**: if a normalized integral cycle `c` pairs
with an integer table `(den, val)` (`den > 0`) to a residue `S % den ≠ 0`, then the induced
`ℚ / ℤ`-cochain `ofIntTable den val` is not the coboundary of *any* normalized `k`-cochain
`η : (Fin k → G) → QModZ` (including those with arbitrarily large denominators). -/
theorem not_coboundary_of_intTable_mod_ne_zero {G : Type*} [MulOneClass G] [Fintype G]
    [DecidableEq G] {k : ℕ} {den : ℕ} (hden : 0 < den) (val : (Fin (k + 1) → G) → ℤ)
    {c : IntegralChain G (k + 1)} (hc : IsNormalizedCycle c)
    (hmod : (c.foldl (fun s a => s + a.2 * val a.1) 0) % (den : ℤ) ≠ 0) :
    ¬ IsNormalizedCoboundary (ofIntTable den val) := by
  apply not_coboundary_of_pair_ne_zero hc
  rw [pair_ofIntTable]
  intro hzero
  have hsum : c.foldl (fun s a => s + a.2 * val a.1) 0 =
      (c.map fun term => term.2 * val term.1).sum := by
    simpa only [zero_add] using foldl_add_eq_sum c (fun term => term.2 * val term.1) 0
  rw [hsum] at hmod
  exact hmod ((mk_int_div_eq_zero_iff hden).mp hzero)

end RationalCircle

section PullbackNaturality

/-- Pullback of a `k`-cochain `ω` on `H` along a monoid homomorphism `φ : G →* H`. -/
def pullback {G H A : Type*} [MulOneClass G] [MulOneClass H] (φ : G →* H) {k : ℕ}
    (ω : (Fin k → H) → A) : (Fin k → G) → A :=
  fun w => ω (φ ∘ w)

theorem face_comp {G H : Type*} [MulOneClass G] [MulOneClass H] (φ : G →* H)
    {k : ℕ} (j : Fin (k + 2)) (w : Fin (k + 1) → G) :
    face j (φ ∘ w) = φ ∘ face j w := by
  funext i
  simp only [face, Function.comp_apply]
  split_ifs <;> simp [map_mul]

/-- Pulling back a normalized cochain along a monoid homomorphism yields a normalized cochain. -/
theorem pullback_normalized {G H A : Type*} [MulOneClass G] [MulOneClass H] [Zero A]
    (φ : G →* H) {k : ℕ} {ω : (Fin k → H) → A} (hω : Normalized ω) :
    Normalized (pullback φ ω) := by
  intro w ⟨i, hi⟩
  exact hω (φ ∘ w) ⟨i, by simp [Function.comp_apply, hi]⟩

/-- The bar differential is natural with respect to pullback along monoid homomorphisms. -/
theorem delta_pullback {G H A : Type*} [MulOneClass G] [MulOneClass H] [AddCommGroup A]
    (φ : G →* H) {k : ℕ} (η : (Fin k → H) → A) :
    delta (pullback φ η) = pullback φ (delta η) := by
  funext w
  simp only [delta, pullback, face_comp]

/-- Pulling back a cocycle along a monoid homomorphism yields a cocycle. -/
theorem pullback_isCocycle {G H A : Type*} [MulOneClass G] [MulOneClass H] [AddCommGroup A]
    (φ : G →* H) {k : ℕ} {ω : (Fin k → H) → A} (hω : IsCocycle ω) :
    IsCocycle (pullback φ ω) := by
  intro w
  have h := congrFun (delta_pullback φ ω) w
  rw [h]
  exact hω (φ ∘ w)

/-- Pulling back a normalized cocycle along a monoid homomorphism yields a normalized cocycle. -/
theorem pullback_isNormalizedCocycle {G H A : Type*} [MulOneClass G] [MulOneClass H]
    [AddCommGroup A] (φ : G →* H) {k : ℕ} {ω : (Fin k → H) → A}
    (hω : IsNormalizedCocycle ω) :
    IsNormalizedCocycle (pullback φ ω) :=
  ⟨pullback_normalized φ hω.1, pullback_isCocycle φ hω.2⟩

/-- Pullback along a monoid homomorphism preserves normalized coboundary equivalence. -/
theorem pullback_cohomologous {G H A : Type*} [MulOneClass G] [MulOneClass H] [AddCommGroup A]
    (φ : G →* H) {k : ℕ} {ω₁ ω₂ : (Fin (k + 1) → H) → A} (h : Cohomologous ω₁ ω₂) :
    Cohomologous (pullback φ ω₁) (pullback φ ω₂) := by
  rcases h with ⟨η, hη, hdiff⟩
  refine ⟨pullback φ η, pullback_normalized φ hη, fun w => ?_⟩
  have hnat := congrFun (delta_pullback φ η) w
  rw [hnat]
  exact hdiff (φ ∘ w)

/-- Pullback along a monoid homomorphism sends normalized coboundaries to normalized coboundaries. -/
theorem pullback_isNormalizedCoboundary {G H A : Type*} [MulOneClass G] [MulOneClass H]
    [AddCommGroup A] (φ : G →* H) {k : ℕ} {ω : (Fin (k + 1) → H) → A}
    (h : IsNormalizedCoboundary ω) :
    IsNormalizedCoboundary (pullback φ ω) := by
  rcases h with ⟨η, hη, hω⟩
  refine ⟨pullback φ η, pullback_normalized φ hη, fun w => ?_⟩
  have hnat := congrFun (delta_pullback φ η) w
  rw [hnat]
  exact hω (φ ∘ w)

theorem pullback_id {G A : Type*} [MulOneClass G] {k : ℕ} (ω : (Fin k → G) → A) :
    pullback (MonoidHom.id G) ω = ω :=
  rfl

theorem pullback_comp {G₁ G₂ G₃ A : Type*} [MulOneClass G₁] [MulOneClass G₂] [MulOneClass G₃]
    (ψ : G₂ →* G₃) (φ : G₁ →* G₂) {k : ℕ} (ω : (Fin k → G₃) → A) :
    pullback (ψ.comp φ) ω = pullback φ (pullback ψ ω) :=
  rfl

end PullbackNaturality

section BoolBridge

/-- Multiplication table lookup in flat row-major layout `prod[x * n + y]!`,
matching `ModularCheck.Twist.mul`. -/
def mulEntry (n : ℕ) (prod : Array ℕ) (x y : ℕ) : ℕ :=
  prod[x * n + y]!

/-- Executable Boolean group-table validator matching `ModularCheck.Twist.group`
(identity `0`, right inverses, closure `< n`, and associativity). -/
def groupCheck (n : ℕ) (prod : Array ℕ) : Bool :=
  let ids := List.range n
  decide (n > 0) && prod.size == n ^ 2 &&
  ids.all fun a =>
    mulEntry n prod a 0 == a && mulEntry n prod 0 a == a &&
    (ids.any fun b => mulEntry n prod a b == 0) &&
    ids.all fun b =>
      decide (mulEntry n prod a b < n) && ids.all fun c =>
        mulEntry n prod a (mulEntry n prod b c) == mulEntry n prod (mulEntry n prod a b) c

private theorem groupCheck_spec {n : ℕ} {prod : Array ℕ} (h : groupCheck n prod = true) :
    0 < n ∧ prod.size = n ^ 2 ∧
    ∀ a < n,
      mulEntry n prod a 0 = a ∧
      mulEntry n prod 0 a = a ∧
      (∃ b < n, mulEntry n prod a b = 0) ∧
      ∀ b < n,
        mulEntry n prod a b < n ∧
        ∀ c < n,
          mulEntry n prod a (mulEntry n prod b c) = mulEntry n prod (mulEntry n prod a b) c := by
  unfold groupCheck at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true,
    List.any_eq_true, List.mem_range] at h
  rcases h with ⟨⟨hpos, hsize⟩, hall⟩
  refine ⟨hpos, hsize, fun a ha => ?_⟩
  rcases hall a ha with ⟨⟨⟨ha0, h0a⟩, ⟨b, hb, hinv⟩⟩, hallb⟩
  exact ⟨ha0, h0a, ⟨b, hb, hinv⟩, fun b hb => hallb b hb⟩

/-- Construct a `GroupTable n` (and thus a Mathlib `Group (Fin n)` via `GroupTable.toGroup`
and `Group T.Carrier`) from a validated Boolean multiplication table `groupCheck n prod = true`. -/
def groupTable_of_bool (n : ℕ) (prod : Array ℕ) (h : groupCheck n prod = true) : GroupTable n where
  pos := (groupCheck_spec h).1
  mul a b :=
    ⟨mulEntry n prod a.val b.val,
      ((groupCheck_spec h).2.2 a.val a.isLt).2.2.2 b.val b.isLt |>.1⟩
  assoc a b c :=
    Fin.ext (((groupCheck_spec h).2.2 a.val a.isLt).2.2.2 b.val b.isLt |>.2 c.val c.isLt).symm
  mul_one a := Fin.ext ((groupCheck_spec h).2.2 a.val a.isLt).1
  right_inv a := by
    obtain ⟨b, hb, hinv⟩ := ((groupCheck_spec h).2.2 a.val a.isLt).2.2.1
    exact ⟨⟨b, hb⟩, Fin.ext hinv⟩

/-- Convert a `d`-word `w : Fin d → T.Carrier` into its `List ℕ` of entries `< n`. -/
def wordToList {n d : ℕ} {T : GroupTable n} (w : Fin d → T.Carrier) : List ℕ :=
  (List.finRange d).map fun j => (w j).val.val

/-- Base-`n` index of a `d`-word `w : Fin d → T.Carrier`, matching `ModularCheck.Twist.atWord`. -/
def wordIdx (n : ℕ) {d : ℕ} {T : GroupTable n} (w : Fin d → T.Carrier) : ℕ :=
  (wordToList w).foldl (fun i x => i * n + x) 0

/-- Convert a `List ℕ` to `Fin d → T.Carrier`, padding out-of-range entries with `1` (`0`). -/
def listToWordPad {n d : ℕ} (T : GroupTable n) (xs : List ℕ) : Fin d → T.Carrier :=
  fun j =>
    if h : xs[j.val]! < n then ⟨⟨xs[j.val]!, h⟩⟩ else ⟨⟨0, T.pos⟩⟩

/-- Lift a list-encoded integral chain to an `IntegralChain T.Carrier d`. -/
def chainToIntegral {n : ℕ} (T : GroupTable n) (d : ℕ) (chain : List (List ℕ × ℤ)) :
    IntegralChain T.Carrier d :=
  chain.map fun a => (listToWordPad T a.1, a.2)

private theorem wordToList_length {n d : ℕ} {T : GroupTable n} (w : Fin d → T.Carrier) :
    (wordToList w).length = d := by
  simp [wordToList]

private theorem wordToList_lt {n d : ℕ} {T : GroupTable n} (w : Fin d → T.Carrier) :
    ∀ x ∈ wordToList w, x < n := by
  intro x hx
  rcases List.mem_map.mp hx with ⟨j, _, rfl⟩
  exact (w j).val.isLt

private theorem carrier_eq {n : ℕ} {T : GroupTable n} {a b : T.Carrier}
    (h : a.val = b.val) : a = b := by
  cases a
  cases b
  exact congrArg GroupTable.Carrier.mk h

private theorem wordToList_getElem! {n d : ℕ} {T : GroupTable n}
    (w : Fin d → T.Carrier) (i : Fin d) :
    (wordToList w)[i.val]! = (w i).val.val := by
  have hi : i.val < (wordToList w).length := by simp [wordToList]
  rw [getElem!_pos (wordToList w) i.val hi]
  simp [wordToList]

private theorem wordToList_injective {n d : ℕ} {T : GroupTable n}
    {w₁ w₂ : Fin d → T.Carrier} (h : wordToList w₁ = wordToList w₂) : w₁ = w₂ := by
  funext i
  have hi : (w₁ i).val.val = (w₂ i).val.val := by
    have hget := congrArg (fun l => l[i.val]!) h
    simpa only [wordToList_getElem!] using hget
  exact carrier_eq (Fin.ext hi)

private theorem wordToList_listToWordPad {n d : ℕ} (T : GroupTable n) (xs : List ℕ)
    (hlen : xs.length = d) (hlt : ∀ x ∈ xs, x < n) :
    wordToList (listToWordPad (d := d) T xs) = xs := by
  apply List.ext_getElem
  · simp [wordToList, hlen]
  · intro i h1 h2
    have hlt_i : xs[i] < n := hlt xs[i] (List.getElem_mem h2)
    have hget : xs[i]?.getD 0 = xs[i] := by simp [List.getElem?_eq_getElem h2]
    simp [wordToList, listToWordPad, hget, hlt_i]

/-- The `j`-th bar face of a `(k + 1)`-word `xs : List ℕ` (for `0 ≤ j ≤ k + 1`). -/
def faceList (n : ℕ) (prod : Array ℕ) (k j : ℕ) (xs : List ℕ) : List ℕ :=
  (List.range k).map fun i =>
    if i + 1 < j then xs[i]!
    else if i + 1 = j then mulEntry n prod xs[i]! xs[i + 1]!
    else xs[i + 1]!

private theorem faceList_wordToList {n k : ℕ} {prod : Array ℕ} (hg : groupCheck n prod = true)
    (j : Fin (k + 2)) (w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier) :
    faceList n prod k j.val (wordToList w) = wordToList (face j w) := by
  apply List.ext_getElem
  · simp [faceList, wordToList]
  · intro i h1 h2
    have hi : i < k := by simpa [faceList] using h1
    let idx : Fin k := ⟨i, hi⟩
    have hget1 : (wordToList w)[i]! = (w idx.castSucc).val.val :=
      wordToList_getElem! w idx.castSucc
    have hget2 : (wordToList w)[i + 1]! = (w idx.succ).val.val :=
      wordToList_getElem! w idx.succ
    have h1_eq : (faceList n prod k j.val (wordToList w))[i] =
        if i + 1 < j.val then (wordToList w)[i]!
        else if i + 1 = j.val then mulEntry n prod (wordToList w)[i]! (wordToList w)[i + 1]!
        else (wordToList w)[i + 1]! := by
      simp [faceList]
    have h2_eq : (wordToList (face j w))[i] = (face j w idx).val.val := by
      simp [wordToList, idx]
    rw [h1_eq, h2_eq, hget1, hget2]
    unfold face
    change _ = (if i + 1 < j.val then w idx.castSucc
                else if i + 1 = j.val then w idx.castSucc * w idx.succ
                else w idx.succ).val.val
    by_cases hlt : i + 1 < j.val
    · rw [if_pos hlt, if_pos hlt]
    · rw [if_neg hlt, if_neg hlt]
      by_cases heq : i + 1 = j.val
      · rw [if_pos heq, if_pos heq]
        rfl
      · rw [if_neg heq, if_neg heq]

/-- Evaluate `δ(basisCochain target)` on a `(k + 1)`-word `xs` using integer arithmetic. -/
def deltaBasisBool (n : ℕ) (prod : Array ℕ) (k : ℕ) (target xs : List ℕ) : ℤ :=
  (List.range (k + 2)).foldl
    (fun acc j =>
      acc + if faceList n prod k j xs == target then (if j % 2 == 0 then 1 else -1) else 0)
    0

private theorem barSign_eq_ite (j : ℕ) :
    barSign j = if j % 2 == 0 then 1 else -1 := by
  induction j with
  | zero => rfl
  | succ m ih =>
    unfold barSign at ih ⊢
    rw [pow_succ, ih]
    have hmod : m % 2 = 0 ∨ m % 2 = 1 := by omega
    rcases hmod with hm | hm
    · have h1 : (m + 1) % 2 = 1 := by omega
      rw [hm, h1]; rfl
    · have h1 : (m + 1) % 2 = 0 := by omega
      rw [hm, h1]; rfl

private theorem list_range_map_sum_eq_fin_sum (m : ℕ) (g : ℕ → ℤ) :
    ((List.range m).map g).sum = ∑ j : Fin m, g j.val := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
      ih, Fin.sum_univ_castSucc]
    rfl

private theorem deltaBasisBool_eq_delta {n k : ℕ} {prod : Array ℕ} (hg : groupCheck n prod = true)
    (u : Fin k → (groupTable_of_bool n prod hg).Carrier)
    (w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier) :
    deltaBasisBool n prod k (wordToList u) (wordToList w) = delta (basisCochain u) w := by
  unfold deltaBasisBool delta
  rw [foldl_add_eq_sum, zero_add, list_range_map_sum_eq_fin_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [faceList_wordToList hg j w, barSign_eq_ite]
  by_cases h : face j w = u
  · rw [h]
    have hbeq : (wordToList u == wordToList u) = true := beq_self_eq_true _
    rw [if_pos hbeq]
    unfold basisCochain
    rw [if_pos rfl, Int.zsmul_eq_mul, mul_one]
  · have hne : wordToList (face j w) ≠ wordToList u := fun heq => h (wordToList_injective heq)
    have hbeq : (wordToList (face j w) == wordToList u) ≠ true := fun hb => hne (beq_iff_eq.mp hb)
    rw [if_neg hbeq]
    unfold basisCochain
    rw [if_neg h, smul_zero]

/-- Executable boundary coefficient of an integral `(k + 1)`-chain at a `k`-word `word`. -/
def boundaryCoeffBool (n : ℕ) (prod : Array ℕ) (k : ℕ) (chain : List (List ℕ × ℤ))
    (word : List ℕ) : ℤ :=
  chain.foldl (fun s a => s + a.2 * deltaBasisBool n prod k word a.1) 0

private theorem boundaryCoeffBool_eq_boundaryCoeff {n k : ℕ} {prod : Array ℕ}
    (hg : groupCheck n prod = true)
    (chain : List (List ℕ × ℤ))
    (hchain : ∀ a ∈ chain, a.1.length = k + 1 ∧ ∀ x ∈ a.1, x < n)
    (u : Fin k → (groupTable_of_bool n prod hg).Carrier) :
    boundaryCoeffBool n prod k chain (wordToList u) =
      boundaryCoeff (chainToIntegral (groupTable_of_bool n prod hg) (k + 1) chain) u := by
  unfold boundaryCoeffBool boundaryCoeff pair chainToIntegral
  rw [foldl_add_eq_sum, zero_add, List.map_map]
  congr 1
  refine List.map_congr_left fun a ha => ?_
  rcases hchain a ha with ⟨hlen, hlt⟩
  have hwl : wordToList (listToWordPad (d := k + 1) (groupTable_of_bool n prod hg) a.1) = a.1 :=
    wordToList_listToWordPad (groupTable_of_bool n prod hg) a.1 hlen hlt
  change a.2 * deltaBasisBool n prod k (wordToList u) a.1 =
    a.2 • delta (basisCochain u) (listToWordPad (d := k + 1) (groupTable_of_bool n prod hg) a.1)
  have hd : deltaBasisBool n prod k (wordToList u) a.1 =
      delta (basisCochain u) (listToWordPad (d := k + 1) (groupTable_of_bool n prod hg) a.1) := by
    have h := deltaBasisBool_eq_delta hg u
      (listToWordPad (d := k + 1) (groupTable_of_bool n prod hg) a.1)
    rwa [hwl] at h
  rw [hd, Int.zsmul_eq_mul]

private theorem chain_pairing_eq {n d : ℕ} (T : GroupTable n) (values : Array ℕ)
    (chain : List (List ℕ × ℤ))
    (hchain : ∀ a ∈ chain, a.1.length = d ∧ ∀ x ∈ a.1, x < n) :
    chain.foldl (fun s a => s + a.2 * ((values[a.1.foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ)) 0 =
      (chainToIntegral T d chain).foldl
        (fun s a => s + a.2 * ((values[wordIdx n a.1]! : ℕ) : ℤ)) 0 := by
  rw [foldl_add_eq_sum, foldl_add_eq_sum, zero_add, zero_add]
  unfold chainToIntegral
  rw [List.map_map]
  congr 1
  refine List.map_congr_left fun a ha => ?_
  rcases hchain a ha with ⟨hlen, hlt⟩
  have hwl : wordToList (listToWordPad (d := d) T a.1) = a.1 :=
    wordToList_listToWordPad T a.1 hlen hlt
  change a.2 * ((values[a.1.foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ) =
    a.2 * ((values[wordIdx n (listToWordPad (d := d) T a.1)]! : ℕ) : ℤ)
  unfold wordIdx
  rw [hwl]

/-- Universal quantifier over all `d`-words with entries in `{0, ..., n - 1}`,
matching `ModularCheck.words`. -/
def wordsBool (n : ℕ) : ℕ → (List ℕ → Bool) → Bool
  | 0, f => f []
  | d + 1, f => (List.range n).all fun i => wordsBool n d fun xs => f (i :: xs)

private theorem wordsBool_sound {n d : ℕ} {f : List ℕ → Bool} (h : wordsBool n d f = true)
    (xs : List ℕ) (hlen : xs.length = d) (hlt : ∀ x ∈ xs, x < n) : f xs = true := by
  induction xs generalizing d f with
  | nil => subst d; exact h
  | cons x xs ih =>
    subst d
    simp only [List.length_cons, wordsBool, List.all_eq_true, List.mem_range] at h
    exact ih (h x (hlt x List.mem_cons_self)) rfl
      (fun y hy => hlt y (List.mem_cons_of_mem x hy))

/-- Executable Boolean detector matching `ModularCheck.Twist.detects`:
checks that `d > 0`, `den > 0`, every chain word has length `d` and entries `< n`,
every non-degenerate `(d - 1)`-word has vanishing boundary coefficient, and the
chain-cochain pairing has nonzero residue modulo `den`. -/
def detectsCheck (n : ℕ) (prod : Array ℕ) (den : ℕ) (values : Array ℕ) (d : ℕ)
    (chain : List (List ℕ × ℤ)) : Bool :=
  decide (d > 0) && decide (den > 0) &&
  (chain.all fun a => a.1.length == d && a.1.all fun x => decide (x < n)) &&
  (wordsBool n (d - 1) fun xs => xs.contains 0 || boundaryCoeffBool n prod (d - 1) chain xs == 0) &&
  (chain.foldl (fun s a => s + a.2 * ((values[a.1.foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ)) 0) %
    (den : ℤ) != 0

/-- **End-to-end Boolean-to-Mathlib soundness of `detectsCheck`**:
if `groupCheck n prod = true`, `den > 0`, and `detectsCheck n prod den values (k + 1) chain = true`,
then the induced `ℚ / ℤ`-cochain on `(groupTable_of_bool n prod hg).Carrier` is NOT the
bar coboundary of *any* normalized `k`-cochain over `ℚ / ℤ` (of any denominator). -/
theorem detects_implies_not_coboundary
    {n : ℕ} {prod : Array ℕ} {den : ℕ} {values : Array ℕ} {k : ℕ}
    {chain : List (List ℕ × ℤ)}
    (hg : groupCheck n prod = true)
    (hden : 0 < den)
    (hdet : detectsCheck n prod den values (k + 1) chain = true) :
    ¬ IsNormalizedCoboundary
        (G := (groupTable_of_bool n prod hg).Carrier)
        (ofIntTable den (fun w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier =>
          ((values[wordIdx n w]! : ℕ) : ℤ))) := by
  unfold detectsCheck at hdet
  simp only [Nat.add_sub_cancel, Bool.and_eq_true] at hdet
  rcases hdet with ⟨⟨⟨⟨_, _⟩, hchainB⟩, hwordsB⟩, hmodB⟩
  have hchain : ∀ a ∈ chain, a.1.length = k + 1 ∧ ∀ x ∈ a.1, x < n := by
    simp only [List.all_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hchainB
    exact hchainB
  have hcycle : IsNormalizedCycle (chainToIntegral (groupTable_of_bool n prod hg) (k + 1) chain) := by
    intro u hnondeg
    have hw := wordsBool_sound hwordsB (wordToList u) (wordToList_length u) (wordToList_lt u)
    simp only [Bool.or_eq_true, beq_iff_eq] at hw
    rcases hw with hzero | hbdry
    · exfalso
      have hmem : 0 ∈ wordToList u := List.mem_of_elem_eq_true hzero
      rcases List.mem_map.mp hmem with ⟨i, _, hi⟩
      apply hnondeg i
      exact carrier_eq (Fin.ext hi)
    · rw [← boundaryCoeffBool_eq_boundaryCoeff hg chain hchain u]
      exact hbdry
  have hmod :
      ((chainToIntegral (groupTable_of_bool n prod hg) (k + 1) chain).foldl
        (fun s a => s + a.2 * ((values[wordIdx n a.1]! : ℕ) : ℤ)) 0) % (den : ℤ) ≠ 0 := by
    rw [← chain_pairing_eq (groupTable_of_bool n prod hg) values chain hchain]
    exact bne_iff_ne.mp hmodB
  exact not_coboundary_of_intTable_mod_ne_zero hden _ hcycle hmod

/-- Executable Boolean group-homomorphism validator checking `φ(0) = 0`, range `< irN`,
and `φ(x *_{uv} y) = φ(x) *_{ir} φ(y)` on every pair of elements. -/
def homCheck (uvN : ℕ) (uvProd : Array ℕ) (irN : ℕ) (irProd : Array ℕ) (φ : Array ℕ) : Bool :=
  φ.size == uvN && φ[0]! == 0 &&
  (List.range uvN).all fun x =>
    decide (φ[x]! < irN) &&
    (List.range uvN).all fun y =>
      φ[mulEntry uvN uvProd x y]! == mulEntry irN irProd φ[x]! φ[y]!

private theorem homCheck_spec {uvN irN : ℕ} {uvProd irProd φ : Array ℕ}
    (h : homCheck uvN uvProd irN irProd φ = true) :
    φ.size = uvN ∧ φ[0]! = 0 ∧
    ∀ x < uvN, φ[x]! < irN ∧
      ∀ y < uvN, φ[mulEntry uvN uvProd x y]! = mulEntry irN irProd φ[x]! φ[y]! := by
  unfold homCheck at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true,
    List.mem_range] at h
  exact ⟨h.1.1, h.1.2, fun x hx => h.2 x hx⟩

/-- Realize a validated Boolean homomorphism table `homCheck uvN uvProd irN irProd φ = true`
as a genuine Mathlib `MonoidHom` between the realized group carriers. -/
noncomputable def homOfBool {uvN irN : ℕ} {uvProd irProd φ : Array ℕ}
    (huv : groupCheck uvN uvProd = true)
    (hir : groupCheck irN irProd = true)
    (hhom : homCheck uvN uvProd irN irProd φ = true) :
    (groupTable_of_bool uvN uvProd huv).Carrier →*
    (groupTable_of_bool irN irProd hir).Carrier :=
  GroupTable.hom (groupTable_of_bool uvN uvProd huv) (groupTable_of_bool irN irProd hir)
    (fun x => ⟨φ[x.val]!, ((homCheck_spec hhom).2.2 x.val x.isLt).1⟩)
    (Fin.ext (homCheck_spec hhom).2.1)
    (fun x y => Fin.ext (((homCheck_spec hhom).2.2 x.val x.isLt).2 y.val y.isLt))

/-- Executable bar differential of an integer-valued `k`-cochain table on a `(k + 1)`-word. -/
def deltaIntBool (n : ℕ) (prod : Array ℕ) (values : Array ℕ) (k : ℕ) (xs : List ℕ) : ℤ :=
  (List.range (k + 2)).foldl
    (fun acc j =>
      let f := faceList n prod k j xs
      let v : ℤ := ((values[f.foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ)
      acc + if j % 2 == 0 then v else -v)
    0

private theorem delta_ofIntTable_eq {n k : ℕ} {prod : Array ℕ} (hg : groupCheck n prod = true)
    (den : ℕ) (values : Array ℕ)
    (w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier) :
    delta (ofIntTable den fun u : Fin k → (groupTable_of_bool n prod hg).Carrier =>
      ((values[wordIdx n u]! : ℕ) : ℤ)) w =
    QuotientAddGroup.mk ((deltaIntBool n prod values k (wordToList w) : ℚ) / (den : ℚ)) := by
  unfold delta ofIntTable
  have hmk :
      (∑ j : Fin (k + 2), barSign j.val •
          (QuotientAddGroup.mk
            ((((values[wordIdx n (face j w)]! : ℕ) : ℤ) : ℚ) / (den : ℚ)) : QModZ)) =
      QuotientAddGroup.mk
        (∑ j : Fin (k + 2), barSign j.val •
          ((((values[wordIdx n (face j w)]! : ℕ) : ℤ) : ℚ) / (den : ℚ))) := by
    change _ = (QuotientAddGroup.mk' (AddSubgroup.zmultiples (1 : ℚ))) _
    rw [map_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    change _ = QuotientAddGroup.mk _
    rw [QuotientAddGroup.mk_zsmul]
  rw [hmk]
  congr 1
  have hsum :
      (∑ j : Fin (k + 2), barSign j.val •
          ((((values[wordIdx n (face j w)]! : ℕ) : ℤ) : ℚ) / (den : ℚ))) =
      ((∑ j : Fin (k + 2),
          barSign j.val * ((values[wordIdx n (face j w)]! : ℕ) : ℤ) : ℤ) : ℚ) / (den : ℚ) := by
    rw [Int.cast_sum, div_eq_mul_inv, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [zsmul_eq_mul, Int.cast_mul, div_eq_mul_inv, mul_assoc]
  rw [hsum]
  refine congrArg (fun z : ℤ => (z : ℚ) / (den : ℚ)) ?_
  unfold deltaIntBool
  rw [foldl_add_eq_sum, zero_add, list_range_map_sum_eq_fin_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [faceList_wordToList hg j w, barSign_eq_ite]
  change (if j.val % 2 == 0 then (1 : ℤ) else -1) * ((values[wordIdx n (face j w)]! : ℕ) : ℤ) =
    if j.val % 2 == 0 then ((values[wordIdx n (face j w)]! : ℕ) : ℤ)
    else -((values[wordIdx n (face j w)]! : ℕ) : ℤ)
  by_cases hmod : (j.val % 2 == 0) = true
  · rw [if_pos hmod, if_pos hmod, one_mul]
  · rw [if_neg hmod, if_neg hmod, neg_one_mul]

/-- Executable Boolean pullback-cohomology validator: verifies positive degree and
denominators, `homCheck uvN uvProd irN irProd φ`, normalization of the `(d - 1)`-cochain
witness `pVal`, and `φ* ω - η = δp` modulo `1` on every `d`-word in `uv`. -/
def pullbackCheck (irN : ℕ) (irProd : Array ℕ) (irDen : ℕ) (irVal : Array ℕ)
    (uvN : ℕ) (uvProd : Array ℕ) (uvDen : ℕ) (uvVal : Array ℕ)
    (pDen : ℕ) (pVal : Array ℕ) (d : ℕ) (φ : Array ℕ) : Bool :=
  decide (d > 0) && decide (irDen > 0) && decide (uvDen > 0) && decide (pDen > 0) &&
  homCheck uvN uvProd irN irProd φ &&
  (wordsBool uvN (d - 1) fun xs =>
    !xs.contains 0 || pVal[xs.foldl (fun i x => i * uvN + x) 0]! == 0) &&
  (wordsBool uvN d fun xs =>
    let a : ℤ := ((irVal[(xs.map fun x => φ[x]!).foldl (fun i x => i * irN + x) 0]! : ℕ) : ℤ)
    let b : ℤ := ((uvVal[xs.foldl (fun i x => i * uvN + x) 0]! : ℕ) : ℤ)
    let dp : ℤ := deltaIntBool uvN uvProd pVal (d - 1) xs
    ((a * (uvDen : ℤ) - b * (irDen : ℤ)) * (pDen : ℤ) -
      dp * (irDen : ℤ) * (uvDen : ℤ)) %
      ((irDen : ℤ) * (uvDen : ℤ) * (pDen : ℤ)) == 0)

theorem pullbackCheck_hom {irN uvN irDen uvDen pDen d : ℕ}
    {irProd irVal uvProd uvVal pVal φ : Array ℕ}
    (h : pullbackCheck irN irProd irDen irVal uvN uvProd uvDen uvVal pDen pVal d φ = true) :
    homCheck uvN uvProd irN irProd φ = true := by
  unfold pullbackCheck at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hhom⟩, _⟩, _⟩
  exact hhom

private theorem qmodz_sub_sub_eq_zero_of_mod {a b dp : ℤ} {aDen bDen pDen : ℕ}
    (haDen : 0 < aDen) (hbDen : 0 < bDen) (hpDen : 0 < pDen)
    (hmod : ((a * (bDen : ℤ) - b * (aDen : ℤ)) * (pDen : ℤ) -
      dp * (aDen : ℤ) * (bDen : ℤ)) % ((aDen : ℤ) * (bDen : ℤ) * (pDen : ℤ)) = 0) :
    (QuotientAddGroup.mk ((a : ℚ) / (aDen : ℚ)) : QModZ) -
      QuotientAddGroup.mk ((b : ℚ) / (bDen : ℚ)) =
      QuotientAddGroup.mk ((dp : ℚ) / (pDen : ℚ)) := by
  apply sub_eq_zero.mp
  rw [← QuotientAddGroup.mk_sub, ← QuotientAddGroup.mk_sub]
  have hdenPos : 0 < aDen * bDen * pDen := Nat.mul_pos (Nat.mul_pos haDen hbDen) hpDen
  have h1 : (aDen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt haDen)
  have h2 : (bDen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hbDen)
  have h3 : (pDen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hpDen)
  have h123 : ((aDen * bDen * pDen : ℕ) : ℚ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.ne_of_gt hdenPos)
  have hq :
      (a : ℚ) / (aDen : ℚ) - (b : ℚ) / (bDen : ℚ) - (dp : ℚ) / (pDen : ℚ) =
      ((((a * (bDen : ℤ) - b * (aDen : ℤ)) * (pDen : ℤ) -
          dp * (aDen : ℤ) * (bDen : ℤ) : ℤ) : ℚ) /
        ((aDen * bDen * pDen : ℕ) : ℚ)) := by
    rw [eq_div_iff h123, sub_mul, sub_mul, Nat.cast_mul, Nat.cast_mul]
    have ha : (a : ℚ) / (aDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ)) =
        (a : ℚ) * (bDen : ℚ) * (pDen : ℚ) := by
      calc
        (a : ℚ) / (aDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ))
          = ((a : ℚ) / (aDen : ℚ) * (aDen : ℚ)) * ((bDen : ℚ) * (pDen : ℚ)) := by ring
        _ = (a : ℚ) * (bDen : ℚ) * (pDen : ℚ) := by rw [div_mul_cancel₀ _ h1]; ring
    have hb : (b : ℚ) / (bDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ)) =
        (b : ℚ) * (aDen : ℚ) * (pDen : ℚ) := by
      calc
        (b : ℚ) / (bDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ))
          = ((b : ℚ) / (bDen : ℚ) * (bDen : ℚ)) * ((aDen : ℚ) * (pDen : ℚ)) := by ring
        _ = (b : ℚ) * (aDen : ℚ) * (pDen : ℚ) := by rw [div_mul_cancel₀ _ h2]; ring
    have hdp : (dp : ℚ) / (pDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ)) =
        (dp : ℚ) * (aDen : ℚ) * (bDen : ℚ) := by
      calc
        (dp : ℚ) / (pDen : ℚ) * ((aDen : ℚ) * (bDen : ℚ) * (pDen : ℚ))
          = ((dp : ℚ) / (pDen : ℚ) * (pDen : ℚ)) * ((aDen : ℚ) * (bDen : ℚ)) := by ring
        _ = (dp : ℚ) * (aDen : ℚ) * (bDen : ℚ) := by rw [div_mul_cancel₀ _ h3]; ring
    rw [ha, hb, hdp]
    simp only [Int.cast_sub, Int.cast_mul, Int.cast_natCast]
    ring
  rw [hq, mk_int_div_eq_zero_iff hdenPos]
  simpa only [Nat.cast_mul] using hmod

private theorem qmodz_eq_of_mod {a dp : ℤ} {aDen pDen : ℕ}
    (haDen : 0 < aDen) (hpDen : 0 < pDen)
    (hmod : (a * (pDen : ℤ) - dp * (aDen : ℤ)) % ((aDen : ℤ) * (pDen : ℤ)) = 0) :
    (QuotientAddGroup.mk ((a : ℚ) / (aDen : ℚ)) : QModZ) =
      QuotientAddGroup.mk ((dp : ℚ) / (pDen : ℚ)) := by
  have h := qmodz_sub_sub_eq_zero_of_mod (b := 0) haDen Nat.one_pos hpDen (by
    simpa only [Nat.cast_one, mul_one, zero_mul, sub_zero] using hmod)
  have h0 : (QuotientAddGroup.mk (((0 : ℤ) : ℚ) / ((1 : ℕ) : ℚ)) : QModZ) = 0 := by
    simp only [Int.cast_zero, zero_div]
    rfl
  rw [h0, sub_zero] at h
  exact h

/-- **End-to-end Boolean-to-Mathlib pullback soundness**:
if `groupCheck irN irProd = true`, `groupCheck uvN uvProd = true`, and
`pullbackCheck ... (k + 1) φ = true`, then `φ` induces a genuine Mathlib `MonoidHom`
`homOfBool` and the pulled-back IR `ℚ / ℤ`-cochain is `Cohomologous` in the normalized
bar complex over `ℚ / ℤ` to the UV `ℚ / ℤ`-cochain. -/
theorem pullback_implies_cohomologous
    {irN uvN irDen uvDen pDen k : ℕ}
    {irProd irVal uvProd uvVal pVal φ : Array ℕ}
    (hir : groupCheck irN irProd = true)
    (huv : groupCheck uvN uvProd = true)
    (hpb : pullbackCheck irN irProd irDen irVal uvN uvProd uvDen uvVal pDen pVal (k + 1) φ = true) :
    Cohomologous
      (G := (groupTable_of_bool uvN uvProd huv).Carrier)
      (pullback (homOfBool huv hir (pullbackCheck_hom hpb))
        (ofIntTable irDen (fun w : Fin (k + 1) → (groupTable_of_bool irN irProd hir).Carrier =>
          ((irVal[wordIdx irN w]! : ℕ) : ℤ))))
      (ofIntTable uvDen (fun w : Fin (k + 1) → (groupTable_of_bool uvN uvProd huv).Carrier =>
        ((uvVal[wordIdx uvN w]! : ℕ) : ℤ))) := by
  have hpb_unfold := hpb
  unfold pullbackCheck at hpb_unfold
  simp only [Nat.add_sub_cancel, Bool.and_eq_true, decide_eq_true_eq] at hpb_unfold
  rcases hpb_unfold with ⟨⟨⟨⟨⟨⟨_, hirDen⟩, huvDen⟩, hpDen⟩, _⟩, hnormB⟩, hequivB⟩
  refine ⟨ofIntTable pDen (fun u : Fin k → (groupTable_of_bool uvN uvProd huv).Carrier =>
    ((pVal[wordIdx uvN u]! : ℕ) : ℤ)), ?_, ?_⟩
  · intro u ⟨i, hi⟩
    have hw := wordsBool_sound hnormB (wordToList u) (wordToList_length u) (wordToList_lt u)
    have hmem : (wordToList u).contains 0 = true := by
      apply List.elem_eq_true_of_mem
      refine List.mem_map.mpr ⟨i, List.mem_finRange i, ?_⟩
      exact congrArg (fun x => x.val.val) hi
    simp only [hmem, Bool.not_true, Bool.false_or, beq_iff_eq] at hw
    unfold ofIntTable wordIdx
    dsimp only
    rw [hw]
    simp only [Nat.cast_zero, Int.cast_zero, zero_div]
    rfl
  · intro w
    have hw := wordsBool_sound hequivB (wordToList w) (wordToList_length w) (wordToList_lt w)
    have hmod :
        ((((irVal[((wordToList w).map fun x => φ[x]!).foldl (fun i x => i * irN + x) 0]! : ℕ) : ℤ) * (uvDen : ℤ) -
          ((uvVal[(wordToList w).foldl (fun i x => i * uvN + x) 0]! : ℕ) : ℤ) * (irDen : ℤ)) * (pDen : ℤ) -
          deltaIntBool uvN uvProd pVal k (wordToList w) * (irDen : ℤ) * (uvDen : ℤ)) %
          ((irDen : ℤ) * (uvDen : ℤ) * (pDen : ℤ)) = 0 :=
      beq_iff_eq.mp hw
    rw [delta_ofIntTable_eq huv pDen pVal w]
    have hwl_comp :
        wordToList (homOfBool huv hir (pullbackCheck_hom hpb) ∘ w) =
          (wordToList w).map fun x => φ[x]! := by
      unfold wordToList
      rw [List.map_map]
      rfl
    unfold pullback ofIntTable wordIdx
    dsimp only
    rw [hwl_comp]
    exact qmodz_sub_sub_eq_zero_of_mod hirDen huvDen hpDen hmod

/-- Pack an array of natural numbers `< r` into a single natural number in base `r`,
enabling GMP-accelerated lookup during kernel `decide +kernel` reduction. -/
def packValues (r : ℕ) (values : Array ℕ) : ℕ :=
  values.toList.foldr (fun v acc => v + r * acc) 0

/-- Extract the `i`-th base-`r` digit of a packed natural number. -/
def unpackDigit (packed r i : ℕ) : ℕ :=
  (packed / r ^ i) % r

private theorem unpack_foldr (r : ℕ) (hr : 0 < r) (xs : List ℕ)
    (hsmall : ∀ x ∈ xs, x < r) (i : ℕ) :
    xs.foldr (fun v acc => v + r * acc) 0 / r ^ i % r = xs[i]?.getD 0 := by
  induction xs generalizing i with
  | nil => simp
  | cons x xs ih =>
    have hx := hsmall x List.mem_cons_self
    cases i with
    | zero => simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hx]
    | succ i =>
      rw [List.foldr_cons, Nat.pow_succ', ← Nat.div_div_eq_div_mul,
        Nat.add_mul_div_left _ _ hr, Nat.div_eq_of_lt hx, Nat.zero_add,
        List.getElem?_cons_succ]
      exact ih (fun y hy => hsmall y (List.mem_cons_of_mem x hy)) i

private theorem unpackDigit_eq (r : ℕ) (hr : 0 < r) (values : Array ℕ)
    (hsmall : values.toList.all (fun v => decide (v < r)) = true) (i : ℕ) :
    unpackDigit (packValues r values) r i = values[i]! := by
  unfold unpackDigit packValues
  have hlt : ∀ x ∈ values.toList, x < r := by
    simp only [List.all_eq_true, decide_eq_true_eq] at hsmall
    exact hsmall
  rw [unpack_foldr r hr values.toList hlt i, getElem!_def, ← Array.getElem?_toList]
  cases values.toList[i]? <;> rfl

private theorem int_sub_mod_eq_zero_of_nat_mod_eq {x y den : ℕ}
    (h : x % den = y % den) : ((x : ℤ) - (y : ℤ)) % (den : ℤ) = 0 := by
  rw [← Int.dvd_iff_emod_eq_zero]
  refine ⟨((x / den : ℕ) : ℤ) - ((y / den : ℕ) : ℤ), ?_⟩
  have hx := congrArg (Nat.cast (R := ℤ)) (Nat.div_add_mod x den).symm
  have hy := congrArg (Nat.cast (R := ℤ)) (Nat.div_add_mod y den).symm
  simp only [Nat.cast_add, Nat.cast_mul] at hx hy
  rw [hx, hy, h]
  ring

private theorem wordToList_four {n : ℕ} {T : GroupTable n} (w : Fin 4 → T.Carrier) :
    wordToList w = [(w 0).val.val, (w 1).val.val, (w 2).val.val, (w 3).val.val] := by
  have hlen := wordToList_length w
  match h : wordToList w with
  | [x0, x1, x2, x3] =>
    have h0 : x0 = (w 0).val.val :=
      (show x0 = (wordToList w)[(0 : Fin 4).val]! by rw [h]; rfl).trans (wordToList_getElem! w 0)
    have h1 : x1 = (w 1).val.val :=
      (show x1 = (wordToList w)[(1 : Fin 4).val]! by rw [h]; rfl).trans (wordToList_getElem! w 1)
    have h2 : x2 = (w 2).val.val :=
      (show x2 = (wordToList w)[(2 : Fin 4).val]! by rw [h]; rfl).trans (wordToList_getElem! w 2)
    have h3 : x3 = (w 3).val.val :=
      (show x3 = (wordToList w)[(3 : Fin 4).val]! by rw [h]; rfl).trans (wordToList_getElem! w 3)
    rw [h0, h1, h2, h3]
  | [] => simp only [h, List.length_nil] at hlen; omega
  | [_] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | [_, _] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | [_, _, _] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | _ :: _ :: _ :: _ :: _ :: _ => simp only [h, List.length_cons] at hlen; omega

private theorem wordToList_five {n : ℕ} {T : GroupTable n} (w : Fin 5 → T.Carrier) :
    wordToList w =
      [(w 0).val.val, (w 1).val.val, (w 2).val.val, (w 3).val.val, (w 4).val.val] := by
  have hlen := wordToList_length w
  match h : wordToList w with
  | [x0, x1, x2, x3, x4] =>
    have h0 : x0 = (w 0).val.val :=
      (show x0 = (wordToList w)[(0 : Fin 5).val]! by rw [h]; rfl).trans (wordToList_getElem! w 0)
    have h1 : x1 = (w 1).val.val :=
      (show x1 = (wordToList w)[(1 : Fin 5).val]! by rw [h]; rfl).trans (wordToList_getElem! w 1)
    have h2 : x2 = (w 2).val.val :=
      (show x2 = (wordToList w)[(2 : Fin 5).val]! by rw [h]; rfl).trans (wordToList_getElem! w 2)
    have h3 : x3 = (w 3).val.val :=
      (show x3 = (wordToList w)[(3 : Fin 5).val]! by rw [h]; rfl).trans (wordToList_getElem! w 3)
    have h4 : x4 = (w 4).val.val :=
      (show x4 = (wordToList w)[(4 : Fin 5).val]! by rw [h]; rfl).trans (wordToList_getElem! w 4)
    rw [h0, h1, h2, h3, h4]
  | [] => simp only [h, List.length_nil] at hlen; omega
  | [_] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | [_, _] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | [_, _, _] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | [_, _, _, _] => simp only [h, List.length_cons, List.length_nil] at hlen; omega
  | _ :: _ :: _ :: _ :: _ :: _ :: _ => simp only [h, List.length_cons] at hlen; omega

private theorem deltaIntBool_three (n : ℕ) (prod values : Array ℕ) (a b c e : ℕ) :
    deltaIntBool n prod values 3 [a, b, c, e] =
      ((values[(b * n + c) * n + e]! +
        values[(a * n + mulEntry n prod b c) * n + e]! +
        values[(a * n + b) * n + c]! : ℕ) : ℤ) -
      ((values[(mulEntry n prod a b * n + c) * n + e]! +
        values[(a * n + b) * n + mulEntry n prod c e]! : ℕ) : ℤ) := by
  have h : deltaIntBool n prod values 3 [a, b, c, e] =
      (0 : ℤ) +
        ((values[((0 * n + b) * n + c) * n + e]! : ℕ) : ℤ) +
        -((values[((0 * n + mulEntry n prod a b) * n + c) * n + e]! : ℕ) : ℤ) +
        ((values[((0 * n + a) * n + mulEntry n prod b c) * n + e]! : ℕ) : ℤ) +
        -((values[((0 * n + a) * n + b) * n + mulEntry n prod c e]! : ℕ) : ℤ) +
        ((values[((0 * n + a) * n + b) * n + c]! : ℕ) : ℤ) := rfl
  rw [h]
  simp only [Nat.zero_mul, Nat.zero_add, Nat.cast_add]
  ring

private theorem deltaIntBool_four (n : ℕ) (prod values : Array ℕ) (a b c e g : ℕ) :
    deltaIntBool n prod values 4 [a, b, c, e, g] =
      ((values[((b * n + c) * n + e) * n + g]! +
        values[((a * n + mulEntry n prod b c) * n + e) * n + g]! +
        values[((a * n + b) * n + c) * n + mulEntry n prod e g]! : ℕ) : ℤ) -
      ((values[((mulEntry n prod a b * n + c) * n + e) * n + g]! +
        values[((a * n + b) * n + mulEntry n prod c e) * n + g]! +
        values[((a * n + b) * n + c) * n + e]! : ℕ) : ℤ) := by
  have h : deltaIntBool n prod values 4 [a, b, c, e, g] =
      (0 : ℤ) +
        ((values[(((0 * n + b) * n + c) * n + e) * n + g]! : ℕ) : ℤ) +
        -((values[(((0 * n + mulEntry n prod a b) * n + c) * n + e) * n + g]! : ℕ) : ℤ) +
        ((values[(((0 * n + a) * n + mulEntry n prod b c) * n + e) * n + g]! : ℕ) : ℤ) +
        -((values[(((0 * n + a) * n + b) * n + mulEntry n prod c e) * n + g]! : ℕ) : ℤ) +
        ((values[(((0 * n + a) * n + b) * n + c) * n + mulEntry n prod e g]! : ℕ) : ℤ) +
        -((values[(((0 * n + a) * n + b) * n + c) * n + e]! : ℕ) : ℤ) := rfl
  rw [h]
  simp only [Nat.zero_mul, Nat.zero_add, Nat.cast_add]
  ring

/-- Executable Boolean normalized-cocycle validator: verifies `den > 0`, bounded dense
table entries, normalization (vanishing on degenerate words containing `0`), and the bar
cocycle condition `δω = 0 mod 1` on every `(d + 1)`-word. Uses base-`den` packing and
specialized degree-3/4 loops so kernel `decide +kernel` stays fast for `H⁴(ℤ₂ × ℤ₂)`. -/
def closedCheck (n : ℕ) (prod : Array ℕ) (den : ℕ) (values : Array ℕ) (d : ℕ) : Bool :=
  let pk := packValues den values
  decide (den > 0) &&
  values.size == n ^ d &&
  values.toList.all (fun v => decide (v < den)) &&
  (wordsBool n d fun xs =>
    !xs.contains 0 || unpackDigit pk den (xs.foldl (fun i x => i * n + x) 0) == 0) &&
  if d == 3 then
    let ids := List.range n
    let f := fun a b c => unpackDigit pk den ((a * n + b) * n + c)
    ids.all fun a => ids.all fun b => ids.all fun c => ids.all fun e =>
      (f b c e + f a (mulEntry n prod b c) e + f a b c) % den ==
      (f (mulEntry n prod a b) c e + f a b (mulEntry n prod c e)) % den
  else if d == 4 then
    let ids := List.range n
    let f := fun a b c e => unpackDigit pk den (((a * n + b) * n + c) * n + e)
    ids.all fun a => ids.all fun b => ids.all fun c => ids.all fun e => ids.all fun g =>
      (f b c e g + f a (mulEntry n prod b c) e g + f a b c (mulEntry n prod e g)) % den ==
      (f (mulEntry n prod a b) c e g + f a b (mulEntry n prod c e) g + f a b c e) % den
  else
    wordsBool n (d + 1) fun xs =>
      deltaIntBool n prod values d xs % (den : ℤ) == 0

/-- **End-to-end Boolean-to-Mathlib normalized-cocycle soundness**:
if `groupCheck n prod = true` and `closedCheck n prod den values d = true`, then the
induced `ℚ / ℤ`-cochain on `(groupTable_of_bool n prod hg).Carrier` is a genuine
normalized bar cocycle (`Normalized ω ∧ IsCocycle ω`). -/
theorem closed_implies_normalized_cocycle
    {n den d : ℕ} {prod values : Array ℕ}
    (hg : groupCheck n prod = true)
    (hc : closedCheck n prod den values d = true) :
    let ω := ofIntTable den (fun w : Fin d → (groupTable_of_bool n prod hg).Carrier =>
      ((values[wordIdx n w]! : ℕ) : ℤ))
    Normalized ω ∧ IsCocycle ω := by
  unfold closedCheck at hc
  dsimp only at hc
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
  rcases hc with ⟨⟨⟨⟨hden, _⟩, hsmall⟩, hnormB⟩, hcocB⟩
  constructor
  · intro u ⟨i, hi⟩
    have hw := wordsBool_sound hnormB (wordToList u) (wordToList_length u) (wordToList_lt u)
    have hmem : (wordToList u).contains 0 = true := by
      apply List.elem_eq_true_of_mem
      refine List.mem_map.mpr ⟨i, List.mem_finRange i, ?_⟩
      exact congrArg (fun x => x.val.val) hi
    simp only [hmem, Bool.not_true, Bool.false_or, beq_iff_eq] at hw
    rw [unpackDigit_eq den hden values hsmall] at hw
    unfold ofIntTable wordIdx
    dsimp only
    rw [hw]
    simp only [Nat.cast_zero, Int.cast_zero, zero_div]
    rfl
  · intro w
    rw [delta_ofIntTable_eq hg den values w, mk_int_div_eq_zero_iff hden]
    by_cases h3 : d = 3
    · subst h3
      have hif3 : ((3 == 3) = true) := rfl
      rw [if_pos hif3] at hcocB
      simp only [List.all_eq_true, List.mem_range, beq_iff_eq] at hcocB
      have hmod := hcocB (w 0).val.val (w 0).val.isLt (w 1).val.val (w 1).val.isLt
        (w 2).val.val (w 2).val.isLt (w 3).val.val (w 3).val.isLt
      simp only [unpackDigit_eq den hden values hsmall] at hmod
      rw [wordToList_four w, deltaIntBool_three]
      exact int_sub_mod_eq_zero_of_nat_mod_eq hmod
    · by_cases h4 : d = 4
      · subst h4
        have hne3 : ¬ ((4 == 3) = true) := by decide
        have hif4 : ((4 == 4) = true) := rfl
        rw [if_neg hne3, if_pos hif4] at hcocB
        simp only [List.all_eq_true, List.mem_range, beq_iff_eq] at hcocB
        have hmod := hcocB (w 0).val.val (w 0).val.isLt (w 1).val.val (w 1).val.isLt
          (w 2).val.val (w 2).val.isLt (w 3).val.val (w 3).val.isLt
          (w 4).val.val (w 4).val.isLt
        simp only [unpackDigit_eq den hden values hsmall] at hmod
        rw [wordToList_five w, deltaIntBool_four]
        exact int_sub_mod_eq_zero_of_nat_mod_eq hmod
      · have hne3 : ¬ ((d == 3) = true) := fun h => h3 (beq_iff_eq.mp h)
        have hne4 : ¬ ((d == 4) = true) := fun h => h4 (beq_iff_eq.mp h)
        rw [if_neg hne3, if_neg hne4] at hcocB
        have hw := wordsBool_sound hcocB (wordToList w) (wordToList_length w) (wordToList_lt w)
        exact beq_iff_eq.mp hw

/-- Executable Boolean cohomological-equivalence validator on a single group: verifies
positive degree and denominators, bounded dense tables, normalization of the `(d - 1)`-cochain
witness `pVal`, and `a - b = δp` modulo `1` on every `d`-word. Uses base-`den` packing and
a specialized degree-4 loop so kernel `decide +kernel` stays fast for `H⁴(ℤ₂ × ℤ₂)`. -/
def equivCheck (n : ℕ) (prod : Array ℕ)
    (aDen : ℕ) (aVal : Array ℕ) (bDen : ℕ) (bVal : Array ℕ)
    (pDen : ℕ) (pVal : Array ℕ) (d : ℕ) : Bool :=
  let pkP := packValues pDen pVal
  decide (d > 0) && decide (aDen > 0) && decide (bDen > 0) && decide (pDen > 0) &&
  aVal.size == n ^ d && bVal.size == n ^ d && pVal.size == n ^ (d - 1) &&
  aVal.toList.all (fun v => decide (v < aDen)) &&
  bVal.toList.all (fun v => decide (v < bDen)) &&
  pVal.toList.all (fun v => decide (v < pDen)) &&
  (wordsBool n (d - 1) fun xs =>
    !xs.contains 0 || unpackDigit pkP pDen (xs.foldl (fun i x => i * n + x) 0) == 0) &&
  if d == 4 then
    let pkA := packValues aDen aVal
    let pkB := packValues bDen bVal
    let ids := List.range n
    let r := aDen * bDen
    let fa := fun i j k l => unpackDigit pkA aDen (((i * n + j) * n + k) * n + l)
    let fb := fun i j k l => unpackDigit pkB bDen (((i * n + j) * n + k) * n + l)
    let fp := fun x y z => unpackDigit pkP pDen ((x * n + y) * n + z)
    ids.all fun i => ids.all fun j => ids.all fun k => ids.all fun l =>
      let pos := fp j k l + fp i (mulEntry n prod j k) l + fp i j k
      let neg := fp (mulEntry n prod i j) k l + fp i j (mulEntry n prod k l)
      (fa i j k l * bDen * pDen + neg * r) % (r * pDen) ==
      (fb i j k l * aDen * pDen + pos * r) % (r * pDen)
  else
    wordsBool n d fun xs =>
      let idx := xs.foldl (fun i x => i * n + x) 0
      let a : ℤ := ((aVal[idx]! : ℕ) : ℤ)
      let b : ℤ := ((bVal[idx]! : ℕ) : ℤ)
      let dp : ℤ := deltaIntBool n prod pVal (d - 1) xs
      ((a * (bDen : ℤ) - b * (aDen : ℤ)) * (pDen : ℤ) -
        dp * (aDen : ℤ) * (bDen : ℤ)) %
        ((aDen : ℤ) * (bDen : ℤ) * (pDen : ℤ)) == 0

/-- **End-to-end Boolean-to-Mathlib cohomological-equivalence soundness**:
if `groupCheck n prod = true` and `equivCheck ... (k + 1) = true`, then the two induced
`ℚ / ℤ`-cochains on `(groupTable_of_bool n prod hg).Carrier` are `Cohomologous` in the
normalized bar complex over `ℚ / ℤ`. -/
theorem equiv_implies_cohomologous
    {n aDen bDen pDen k : ℕ} {prod aVal bVal pVal : Array ℕ}
    (hg : groupCheck n prod = true)
    (heq : equivCheck n prod aDen aVal bDen bVal pDen pVal (k + 1) = true) :
    Cohomologous
      (G := (groupTable_of_bool n prod hg).Carrier)
      (ofIntTable aDen (fun w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier =>
        ((aVal[wordIdx n w]! : ℕ) : ℤ)))
      (ofIntTable bDen (fun w : Fin (k + 1) → (groupTable_of_bool n prod hg).Carrier =>
        ((bVal[wordIdx n w]! : ℕ) : ℤ))) := by
  unfold equivCheck at heq
  dsimp only at heq
  simp only [Nat.add_sub_cancel, Bool.and_eq_true, decide_eq_true_eq] at heq
  rcases heq with
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, haDen⟩, hbDen⟩, hpDen⟩, _⟩, _⟩, _⟩, haSmall⟩, hbSmall⟩, hpSmall⟩, hnormB⟩, hequivB⟩
  refine ⟨ofIntTable pDen (fun u : Fin k → (groupTable_of_bool n prod hg).Carrier =>
    ((pVal[wordIdx n u]! : ℕ) : ℤ)), ?_, ?_⟩
  · intro u ⟨i, hi⟩
    have hw := wordsBool_sound hnormB (wordToList u) (wordToList_length u) (wordToList_lt u)
    have hmem : (wordToList u).contains 0 = true := by
      apply List.elem_eq_true_of_mem
      refine List.mem_map.mpr ⟨i, List.mem_finRange i, ?_⟩
      exact congrArg (fun x => x.val.val) hi
    simp only [hmem, Bool.not_true, Bool.false_or, beq_iff_eq] at hw
    rw [unpackDigit_eq pDen hpDen pVal hpSmall] at hw
    unfold ofIntTable wordIdx
    dsimp only
    rw [hw]
    simp only [Nat.cast_zero, Int.cast_zero, zero_div]
    rfl
  · intro w
    rw [delta_ofIntTable_eq hg pDen pVal w]
    unfold ofIntTable wordIdx
    dsimp only
    apply qmodz_sub_sub_eq_zero_of_mod haDen hbDen hpDen
    by_cases hk : k = 3
    · subst hk
      have hif : ((3 + 1 == 4) = true) := rfl
      rw [if_pos hif] at hequivB
      simp only [List.all_eq_true, List.mem_range, beq_iff_eq] at hequivB
      have hmodNat := hequivB (w 0).val.val (w 0).val.isLt (w 1).val.val (w 1).val.isLt
        (w 2).val.val (w 2).val.isLt (w 3).val.val (w 3).val.isLt
      simp only [unpackDigit_eq aDen haDen aVal haSmall,
        unpackDigit_eq bDen hbDen bVal hbSmall,
        unpackDigit_eq pDen hpDen pVal hpSmall] at hmodNat
      have hmodInt := int_sub_mod_eq_zero_of_nat_mod_eq hmodNat
      rw [wordToList_four w, deltaIntBool_three]
      have hfold :
          ([(w 0).val.val, (w 1).val.val, (w 2).val.val, (w 3).val.val].foldl
            (fun i x => i * n + x) 0) =
            (((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val) * n + (w 3).val.val := by
        simp only [List.foldl, Nat.zero_mul, Nat.zero_add]
      rw [hfold]
      have hEq :
          ((((aVal[(((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val) * n + (w 3).val.val]! : ℕ) : ℤ) * (bDen : ℤ) -
            ((bVal[(((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val) * n + (w 3).val.val]! : ℕ) : ℤ) * (aDen : ℤ)) * (pDen : ℤ) -
            (((pVal[((w 1).val.val * n + (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + mulEntry n prod (w 1).val.val (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val]! : ℕ) : ℤ) -
              ((pVal[(mulEntry n prod (w 0).val.val (w 1).val.val * n + (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + (w 1).val.val) * n + mulEntry n prod (w 2).val.val (w 3).val.val]! : ℕ) : ℤ)) *
              (aDen : ℤ) * (bDen : ℤ)) =
          (((aVal[(((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val) * n + (w 3).val.val]! * bDen * pDen +
              (pVal[(mulEntry n prod (w 0).val.val (w 1).val.val * n + (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + (w 1).val.val) * n + mulEntry n prod (w 2).val.val (w 3).val.val]!) *
                (aDen * bDen) : ℕ) : ℤ) -
            ((bVal[(((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val) * n + (w 3).val.val]! * aDen * pDen +
              (pVal[((w 1).val.val * n + (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + mulEntry n prod (w 1).val.val (w 2).val.val) * n + (w 3).val.val]! +
                pVal[((w 0).val.val * n + (w 1).val.val) * n + (w 2).val.val]!) *
                (aDen * bDen) : ℕ) : ℤ)) := by
        simp only [Nat.cast_add, Nat.cast_mul]
        ring
      rw [hEq]
      simpa only [Nat.cast_mul] using hmodInt
    · have hne : ¬ ((k + 1 == 4) = true) := fun h => hk (by have := beq_iff_eq.mp h; omega)
      rw [if_neg hne] at hequivB
      have hw := wordsBool_sound hequivB (wordToList w) (wordToList_length w) (wordToList_lt w)
      exact beq_iff_eq.mp hw

/-- Multiplication table of a subgroup `sub ⊆ {0, ..., n - 1}`, computed by pulling back
the ambient multiplication table `prod` via `sub.idxOf`. -/
def subProd (n : ℕ) (prod sub : Array ℕ) : Array ℕ :=
  let k := sub.size
  Array.mk ((List.range (k * k)).map fun idx =>
    sub.idxOf (mulEntry n prod sub[idx / k]! sub[idx % k]!))

/-- Executable Boolean subgroup-trivialization validator for a 3-cocycle: verifies
positive denominators, that `sub` forms a valid subgroup of `(n, prod)` via `groupCheck`
and `homCheck` on `subProd`, injectivity of `sub`, normalization of the 2-cochain witness
`pVal`, and `sub* ω = δp` modulo `1` on every 3-word in `sub`. -/
def trivializesCheck (n : ℕ) (prod : Array ℕ) (wDen : ℕ) (wVal : Array ℕ)
    (sub : Array ℕ) (pDen : ℕ) (pVal : Array ℕ) : Bool :=
  let k := sub.size
  let sp := subProd n prod sub
  let ids := List.range k
  decide (wDen > 0) && decide (pDen > 0) &&
  pVal.size == k * k &&
  groupCheck k sp &&
  homCheck k sp n prod sub &&
  (ids.all fun a => ids.all fun b => a == b || sub[a]! != sub[b]!) &&
  (wordsBool k 2 fun xs =>
    !xs.contains 0 || pVal[xs.foldl (fun i x => i * k + x) 0]! == 0) &&
  (wordsBool k 3 fun xs =>
    let w : ℤ := ((wVal[(xs.map fun x => sub[x]!).foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ)
    let dp : ℤ := deltaIntBool k sp pVal 2 xs
    (w * (pDen : ℤ) - dp * (wDen : ℤ)) % ((wDen : ℤ) * (pDen : ℤ)) == 0)

theorem trivializesCheck_subGroup {n wDen pDen : ℕ} {prod wVal sub pVal : Array ℕ}
    (h : trivializesCheck n prod wDen wVal sub pDen pVal = true) :
    groupCheck sub.size (subProd n prod sub) = true := by
  unfold trivializesCheck at h
  dsimp only at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, hsubG⟩, _⟩, _⟩, _⟩, _⟩
  exact hsubG

theorem trivializesCheck_hom {n wDen pDen : ℕ} {prod wVal sub pVal : Array ℕ}
    (h : trivializesCheck n prod wDen wVal sub pDen pVal = true) :
    homCheck sub.size (subProd n prod sub) n prod sub = true := by
  unfold trivializesCheck at h
  dsimp only at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hhom⟩, _⟩, _⟩, _⟩
  exact hhom

/-- **End-to-end Boolean-to-Mathlib subgroup-trivialization soundness**:
if `groupCheck n prod = true` and `trivializesCheck n prod wDen wVal sub pDen pVal = true`,
then `sub` induces an injective Mathlib `MonoidHom` `homOfBool` from the realized subgroup
carrier into `(groupTable_of_bool n prod hg).Carrier` along which the pulled-back 3-cocycle
is a genuine `IsNormalizedCoboundary` over `ℚ / ℤ`. -/
theorem trivializes_implies_pullback_coboundary
    {n wDen pDen : ℕ} {prod wVal sub pVal : Array ℕ}
    (hg : groupCheck n prod = true)
    (htriv : trivializesCheck n prod wDen wVal sub pDen pVal = true) :
    Function.Injective
      (homOfBool (trivializesCheck_subGroup htriv) hg (trivializesCheck_hom htriv)) ∧
    IsNormalizedCoboundary
      (G := (groupTable_of_bool sub.size (subProd n prod sub)
        (trivializesCheck_subGroup htriv)).Carrier)
      (pullback
        (homOfBool (trivializesCheck_subGroup htriv) hg (trivializesCheck_hom htriv))
        (ofIntTable wDen (fun w : Fin (2 + 1) → (groupTable_of_bool n prod hg).Carrier =>
          ((wVal[wordIdx n w]! : ℕ) : ℤ)))) := by
  have htriv_unfold := htriv
  unfold trivializesCheck at htriv_unfold
  dsimp only at htriv_unfold
  simp only [Bool.and_eq_true, decide_eq_true_eq] at htriv_unfold
  rcases htriv_unfold with ⟨⟨⟨⟨⟨⟨⟨hwDen, hpDen⟩, _⟩, _⟩, _⟩, hinjB⟩, hnormB⟩, htrivB⟩
  constructor
  · intro a b hab
    have hval : sub[a.val.val]! = sub[b.val.val]! :=
      congrArg (fun x => x.val.val) hab
    simp only [List.all_eq_true, List.mem_range, Bool.or_eq_true, beq_iff_eq,
      bne_iff_ne] at hinjB
    rcases hinjB a.val.val a.val.isLt b.val.val b.val.isLt with heq | hne
    · exact carrier_eq (Fin.ext heq)
    · exact absurd hval hne
  · refine ⟨ofIntTable pDen (fun u : Fin 2 →
        (groupTable_of_bool sub.size (subProd n prod sub)
          (trivializesCheck_subGroup htriv)).Carrier =>
        ((pVal[wordIdx sub.size u]! : ℕ) : ℤ)), ?_, ?_⟩
    · intro u ⟨i, hi⟩
      have hw := wordsBool_sound hnormB (wordToList u) (wordToList_length u) (wordToList_lt u)
      have hmem : (wordToList u).contains 0 = true := by
        apply List.elem_eq_true_of_mem
        refine List.mem_map.mpr ⟨i, List.mem_finRange i, ?_⟩
        exact congrArg (fun x => x.val.val) hi
      simp only [hmem, Bool.not_true, Bool.false_or, beq_iff_eq] at hw
      unfold ofIntTable wordIdx
      dsimp only
      rw [hw]
      simp only [Nat.cast_zero, Int.cast_zero, zero_div]
      rfl
    · intro w
      have hw := wordsBool_sound htrivB (wordToList w) (wordToList_length w) (wordToList_lt w)
      have hmod :
          (((wVal[((wordToList w).map fun x => sub[x]!).foldl (fun i x => i * n + x) 0]! : ℕ) : ℤ) * (pDen : ℤ) -
            deltaIntBool sub.size (subProd n prod sub) pVal 2 (wordToList w) * (wDen : ℤ)) %
            ((wDen : ℤ) * (pDen : ℤ)) = 0 :=
        beq_iff_eq.mp hw
      rw [delta_ofIntTable_eq (trivializesCheck_subGroup htriv) pDen pVal w]
      have hwl_comp :
          wordToList (homOfBool (trivializesCheck_subGroup htriv) hg (trivializesCheck_hom htriv) ∘ w) =
            (wordToList w).map fun x => sub[x]! := by
        unfold wordToList
        rw [List.map_map]
        rfl
      unfold pullback ofIntTable wordIdx
      dsimp only
      rw [hwl_comp]
      exact qmodz_eq_of_mod hwDen hpDen hmod

end BoolBridge

end WeylLib.AnomalyBridge
