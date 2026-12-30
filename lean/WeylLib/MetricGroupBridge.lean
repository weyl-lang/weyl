import WeylLib.MetricGroup
import WeylLib.AnomalyBridge
import Mathlib.Algebra.Group.MinimalAxioms
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Sets
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
# Mathlib soundness bridge for `WeylLib.MetricGroup`

This module lifts the executable Boolean validators `WeylLib.MetricGroup.metric` and
`WeylLib.MetricGroup.lagrangian` into genuine Mathlib algebraic structures:

1. **Finite abelian group realization (`MetricCarrier`)**: Any finite multiplication table
   accepted by `WeylLib.MetricGroup.metric phases product = true` defines a Mathlib
   `CommGroup` and `Fintype` on `MetricCarrier phases product h` (wrapping `Fin phases.size`
   to avoid typeclass diamonds).
2. **Nondegenerate quadratic form over `ℚ / ℤ`**: Defines the topological spin quadratic form
   `theta : MetricCarrier phases product h → QModZ` and its polarization
   `braidForm x y := theta (x * y) - theta x - theta y`, proving:
   - `theta_one : theta 1 = 0`
   - `theta_inv : theta x⁻¹ = theta x`
   - `braid_symm : braidForm x y = braidForm y x`
   - `braid_mul_right : braidForm x (y * z) = braidForm x y + braidForm x z`
   - `braid_nondegenerate : ∀ x ≠ 1, ∃ y, braidForm x y ≠ 0`
3. **Lagrangian subgroup realization (`lagrangianSubgroup`)**: Any label list accepted by
   `WeylLib.MetricGroup.lagrangian phases product labels = true` defines a Mathlib
   `Subgroup (MetricCarrier phases product h)` that is bosonic (`lagrangian_bosonic`),
   self-orthogonal (`lagrangian_self_orthogonal`), and satisfies
   `Fintype.card L ^ 2 = Fintype.card (MetricCarrier phases product h)` (`lagrangian_card_sq`).
-/

namespace WeylLib.MetricGroupBridge

abbrev QModZ := WeylLib.AnomalyBridge.QModZ

/-- Common denominator of the rational topological spins, matching `WeylLib.MetricGroup`. -/
def den (phases : Array (Nat × Nat)) : Nat :=
  phases.foldl (fun d t => Nat.lcm d t.2) 1

/-- Scaled topological spin numerator `q(a) ∈ {0, ..., den phases - 1}`. -/
def spin (phases : Array (Nat × Nat)) (a : Nat) : Nat :=
  phases[a]!.1 * (den phases / phases[a]!.2)

/-- Group multiplication table lookup. -/
def op (product : Array (Array Nat)) (a b : Nat) : Nat :=
  (product[a]!)[b]!

/-- Scaled braiding phase numerator `b(a, b) = (q(ab) - q(a) - q(b)) mod den`. -/
def braid (phases : Array (Nat × Nat)) (product : Array (Array Nat)) (a b : Nat) : Nat :=
  (spin phases (op product a b) + 2 * den phases - spin phases a - spin phases b) % den phases

section ListHelpers

private theorem length_eraseDupsBy_loop_le {α : Type*} (r : α → α → Bool) (as bs : List α) :
    (List.eraseDupsBy.loop r as bs).length ≤ as.length + bs.length := by
  induction as generalizing bs with
  | nil => simp [List.eraseDupsBy.loop]
  | cons a rest ih =>
    simp only [List.eraseDupsBy.loop]
    split
    · have hle := ih bs
      simp only [List.length_cons]
      omega
    · simpa [List.length_cons, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using ih (a :: bs)

private theorem nodup_of_length_eraseDupsBy_loop {α : Type*} [BEq α] [LawfulBEq α]
    (as bs : List α)
    (hlen : (List.eraseDupsBy.loop (· == ·) as bs).length = as.length + bs.length) :
    as.Nodup ∧ ∀ x ∈ as, x ∉ bs := by
  induction as generalizing bs with
  | nil => simp
  | cons a rest ih =>
    simp only [List.eraseDupsBy.loop] at hlen
    split at hlen
    · have hle := length_eraseDupsBy_loop_le (· == ·) rest bs
      simp only [List.length_cons] at hlen
      omega
    · rename_i hfalse
      have ha_not_mem : a ∉ bs := by
        intro ha
        have htrue : bs.any (fun y => a == y) = true :=
          List.any_eq_true.mpr ⟨a, ha, beq_self_eq_true a⟩
        exact Bool.noConfusion (htrue.symm.trans hfalse)
      have hlen' : (List.eraseDupsBy.loop (· == ·) rest (a :: bs)).length =
          rest.length + (a :: bs).length := by
        simp only [List.length_cons] at hlen ⊢
        omega
      obtain ⟨hnd, hdisj⟩ := ih (a :: bs) hlen'
      refine ⟨List.nodup_cons.mpr ⟨?_, hnd⟩, ?_⟩
      · intro hmem
        exact hdisj a hmem (List.mem_cons.mpr (Or.inl rfl))
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact ha_not_mem
        · intro hxb
          exact hdisj x hx' (List.mem_cons.mpr (Or.inr hxb))

private theorem nodup_of_length_eraseDups {α : Type*} [BEq α] [LawfulBEq α]
    {as : List α} (h : as.eraseDups.length = as.length) : as.Nodup := by
  have h' : (List.eraseDupsBy.loop (· == ·) as []).length =
      as.length + ([] : List α).length := by
    simpa [List.eraseDups, List.eraseDupsBy] using h
  exact (nodup_of_length_eraseDupsBy_loop as [] h').1

end ListHelpers

section MetricGroupRealization

private theorem metric_spec {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    (h : WeylLib.MetricGroup.metric phases product = true) :
    0 < phases.size ∧ 0 < den phases ∧ spin phases 0 = 0 ∧
    ∀ x < phases.size,
      spin phases x < den phases ∧
      op product 0 x = x ∧
      (∃ y < phases.size, op product x y = 0 ∧ spin phases x = spin phases y) ∧
      (x = 0 ∨ ∃ y < phases.size, braid phases product x y ≠ 0) ∧
      ∀ y < phases.size,
        op product x y < phases.size ∧
        op product x y = op product y x ∧
        ∀ z < phases.size,
          op product (op product x y) z = op product x (op product y z) ∧
          braid phases product x (op product y z) =
            (braid phases product x y + braid phases product x z) % den phases := by
  have h' :
      (let ids := List.range phases.size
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
             b x (mul y z) == (b x y + b x z) % d) = true := h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, bne_iff_ne,
    List.all_eq_true, List.any_eq_true, List.mem_range] at h'
  rcases h' with ⟨⟨⟨⟨⟨hsize, _⟩, _⟩, hden⟩, hspin0⟩, hall⟩
  refine ⟨hsize, hden, hspin0, fun x hx => ?_⟩
  rcases hall x hx with ⟨⟨⟨⟨hq, h0x⟩, ⟨y, hy, hinv, hsy⟩⟩, hnd⟩, hally⟩
  refine ⟨hq, h0x, ⟨y, hy, hinv, hsy⟩, hnd, fun y hy => ?_⟩
  rcases hally y hy with ⟨⟨hlt, hcomm⟩, hallz⟩
  exact ⟨hlt, hcomm, fun z hz => hallz z hz⟩

/-- Distinct carrier type wrapping `Fin phases.size` for a validated metric group table,
avoiding typeclass diamonds across distinct group tables of the same order. -/
@[ext]
structure MetricCarrier (phases : Array (Nat × Nat)) (product : Array (Array Nat))
    (h : WeylLib.MetricGroup.metric phases product = true) where
  val : Fin phases.size

instance instDecidableEqCarrier {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    DecidableEq (MetricCarrier phases product h) :=
  fun a b =>
    decidable_of_iff (a.val = b.val)
      ⟨fun e => MetricCarrier.ext e, fun e => congrArg MetricCarrier.val e⟩

/-- Equivalence between `Fin phases.size` and `MetricCarrier phases product h`. -/
def carrierEquiv {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    Fin phases.size ≃ MetricCarrier phases product h where
  toFun := MetricCarrier.mk
  invFun := MetricCarrier.val
  left_inv _ := rfl
  right_inv _ := rfl

instance instFintypeCarrier {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    Fintype (MetricCarrier phases product h) :=
  Fintype.ofEquiv (Fin phases.size) carrierEquiv

private noncomputable def groupOfMetric {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    (h : WeylLib.MetricGroup.metric phases product = true) :
    Group (MetricCarrier phases product h) :=
  have hspec := metric_spec h
  have hsize : 0 < phases.size := hspec.1
  have hmul_lt : ∀ a b : MetricCarrier phases product h,
      op product a.val.val b.val.val < phases.size :=
    fun a b => ((hspec.2.2.2 a.val.val a.val.isLt).2.2.2.2 b.val.val b.val.isLt).1
  have hinv_ex : ∀ a : MetricCarrier phases product h,
      ∃ y < phases.size, op product a.val.val y = 0 ∧ spin phases a.val.val = spin phases y :=
    fun a => (hspec.2.2.2 a.val.val a.val.isLt).2.2.1
  @Group.ofRightAxioms (MetricCarrier phases product h)
    ⟨fun a b => ⟨⟨op product a.val.val b.val.val, hmul_lt a b⟩⟩⟩
    ⟨fun a => ⟨⟨Classical.choose (hinv_ex a), (Classical.choose_spec (hinv_ex a)).1⟩⟩⟩
    ⟨⟨⟨0, hsize⟩⟩⟩
    (fun a b c => by
      apply MetricCarrier.ext
      apply Fin.ext
      exact (((hspec.2.2.2 a.val.val a.val.isLt).2.2.2.2 b.val.val b.val.isLt).2.2
        c.val.val c.val.isLt).1)
    (fun a => by
      apply MetricCarrier.ext
      apply Fin.ext
      have hcomm := ((hspec.2.2.2 a.val.val a.val.isLt).2.2.2.2 0 hsize).2.1
      have h0 := (hspec.2.2.2 a.val.val a.val.isLt).2.1
      exact hcomm.trans h0)
    (fun a => by
      apply MetricCarrier.ext
      apply Fin.ext
      exact (Classical.choose_spec (hinv_ex a)).2.1)

/-- The Mathlib `CommGroup` instance on `MetricCarrier phases product h`. -/
noncomputable instance instCommGroupCarrier {phases : Array (Nat × Nat)}
    {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    CommGroup (MetricCarrier phases product h) :=
  { groupOfMetric h with
    mul_comm := fun a b => by
      apply MetricCarrier.ext
      apply Fin.ext
      exact (((metric_spec h).2.2.2 a.val.val a.val.isLt).2.2.2.2 b.val.val b.val.isLt).2.1 }

theorem one_val {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    ((1 : MetricCarrier phases product h).val : ℕ) = 0 :=
  rfl

theorem mul_val {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) :
    ((x * y).val : ℕ) = op product x.val.val y.val.val :=
  rfl

theorem card_carrier {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    Fintype.card (MetricCarrier phases product h) = phases.size := by
  rw [Fintype.card_congr carrierEquiv.symm, Fintype.card_fin]

end MetricGroupRealization

section QuadraticForm

/-- Topological spin quadratic form `θ : G → ℚ / ℤ` defined by `spin phases x / den phases`. -/
def theta {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x : MetricCarrier phases product h) : QModZ :=
  QuotientAddGroup.mk ((spin phases x.val.val : ℚ) / (den phases : ℚ))

/-- Polarization (braiding bicharacter) `B(x, y) := θ(x · y) - θ(x) - θ(y)` in `ℚ / ℤ`. -/
noncomputable def braidForm {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) : QModZ :=
  theta (x * y) - theta x - theta y

private theorem mk_nat_mod_div_eq {n d : ℕ} (hd : 0 < d) :
    (QuotientAddGroup.mk (((n % d : ℕ) : ℚ) / (d : ℚ)) : QModZ) =
      QuotientAddGroup.mk ((n : ℚ) / (d : ℚ)) := by
  have hdQ : (d : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hd)
  apply sub_eq_zero.mp
  rw [← QuotientAddGroup.mk_sub, QuotientAddGroup.eq_zero_iff, AddSubgroup.mem_zmultiples_iff]
  refine ⟨-(((n / d : ℕ) : ℤ)), ?_⟩
  have hdiv : (n : ℚ) = (d : ℚ) * ((n / d : ℕ) : ℚ) + ((n % d : ℕ) : ℚ) := by
    exact_mod_cast (Nat.div_add_mod n d).symm
  rw [zsmul_eq_mul, mul_one, Int.cast_neg, Int.cast_natCast, ← sub_div, eq_div_iff hdQ, hdiv]
  ring

private theorem mk_nat_div_eq_zero_iff {a d : ℕ} (hd : 0 < d) (ha : a < d) :
    (QuotientAddGroup.mk ((a : ℚ) / (d : ℚ)) : QModZ) = 0 ↔ a = 0 := by
  have hdQ : (d : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hd)
  rw [QuotientAddGroup.eq_zero_iff, AddSubgroup.mem_zmultiples_iff]
  constructor
  · rintro ⟨k, hk⟩
    rw [zsmul_eq_mul, mul_one, eq_div_iff hdQ] at hk
    have hmulQ : ((a : ℤ) : ℚ) = ((k * (d : ℤ) : ℤ) : ℚ) := by
      rw [Int.cast_mul, Int.cast_natCast, Int.cast_natCast]
      exact hk.symm
    have hmul : (a : ℤ) = k * (d : ℤ) := Int.cast_injective hmulQ
    have had : (a : ℤ) < (d : ℤ) := by exact_mod_cast ha
    have hd0 : (0 : ℤ) ≤ (d : ℤ) := Int.natCast_nonneg d
    by_cases h1 : 1 ≤ k
    · have hle : (1 : ℤ) * (d : ℤ) ≤ k * (d : ℤ) := mul_le_mul_of_nonneg_right h1 hd0
      omega
    · by_cases h2 : k ≤ -1
      · have hle : k * (d : ℤ) ≤ (-1 : ℤ) * (d : ℤ) := mul_le_mul_of_nonneg_right h2 hd0
        omega
      · have hk0 : k = 0 := by omega
        subst hk0
        omega
  · rintro rfl
    exact ⟨0, by simp⟩

/-- The polarization `braidForm x y` in `ℚ / ℤ` agrees with the modular braiding formula
`braid phases product x y / den phases`. -/
theorem braidForm_eq_mk_braid {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) :
    braidForm x y =
      QuotientAddGroup.mk ((braid phases product x.val.val y.val.val : ℚ) / (den phases : ℚ)) := by
  have hspec := metric_spec h
  have hden : 0 < den phases := hspec.2.1
  have hdQ : (den phases : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hden)
  have hsx : spin phases x.val.val < den phases := (hspec.2.2.2 x.val.val x.val.isLt).1
  have hsy : spin phases y.val.val < den phases := (hspec.2.2.2 y.val.val y.val.isLt).1
  unfold braid
  rw [mk_nat_mod_div_eq hden]
  set N : ℕ :=
    spin phases (op product x.val.val y.val.val) + 2 * den phases -
      spin phases x.val.val - spin phases y.val.val
  have hN : spin phases (op product x.val.val y.val.val) + 2 * den phases =
      N + spin phases y.val.val + spin phases x.val.val := by
    omega
  have hNQ : (spin phases (op product x.val.val y.val.val) : ℚ) + 2 * (den phases : ℚ) =
      (N : ℚ) + (spin phases y.val.val : ℚ) + (spin phases x.val.val : ℚ) := by
    exact_mod_cast hN
  apply sub_eq_zero.mp
  unfold braidForm theta
  rw [mul_val, ← QuotientAddGroup.mk_sub, ← QuotientAddGroup.mk_sub, ← QuotientAddGroup.mk_sub,
    QuotientAddGroup.eq_zero_iff, AddSubgroup.mem_zmultiples_iff]
  refine ⟨-2, ?_⟩
  rw [zsmul_eq_mul, mul_one, ← sub_div, ← sub_div, ← sub_div, eq_div_iff hdQ, Int.cast_neg,
    Int.cast_ofNat]
  have h1 : (spin phases (op product x.val.val y.val.val) : ℚ) =
      (N : ℚ) + (spin phases y.val.val : ℚ) + (spin phases x.val.val : ℚ) - 2 * (den phases : ℚ) :=
    eq_sub_of_add_eq hNQ
  rw [h1]
  ring

theorem braidForm_eq_zero_iff {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) :
    braidForm x y = 0 ↔ braid phases product x.val.val y.val.val = 0 := by
  have hden : 0 < den phases := (metric_spec h).2.1
  rw [braidForm_eq_mk_braid]
  exact mk_nat_div_eq_zero_iff hden (Nat.mod_lt _ hden)

/-- The identity element has trivial topological spin `θ(1) = 0`. -/
theorem theta_one {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true} :
    theta (1 : MetricCarrier phases product h) = 0 := by
  unfold theta
  rw [one_val, (metric_spec h).2.2.1]
  simp only [Nat.cast_zero, zero_div]
  rfl

/-- The topological spin is inversion-invariant: `θ(x⁻¹) = θ(x)`. -/
theorem theta_inv {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x : MetricCarrier phases product h) :
    theta x⁻¹ = theta x := by
  obtain ⟨y, hy, hxy, hspin⟩ := ((metric_spec h).2.2.2 x.val.val x.val.isLt).2.2.1
  let y' : MetricCarrier phases product h := ⟨⟨y, hy⟩⟩
  have hmul : x * y' = 1 := by
    apply MetricCarrier.ext
    apply Fin.ext
    exact hxy
  have hyeq : y' = x⁻¹ := by
    calc
      y' = x⁻¹ * (x * y') := by rw [← mul_assoc, inv_mul_cancel, one_mul]
      _ = x⁻¹ := by rw [hmul, mul_one]
  rw [← hyeq]
  unfold theta
  change QuotientAddGroup.mk ((spin phases y : ℚ) / (den phases : ℚ)) =
    QuotientAddGroup.mk ((spin phases x.val.val : ℚ) / (den phases : ℚ))
  rw [hspin]

/-- The braiding pairing is symmetric: `B(x, y) = B(y, x)`. -/
theorem braid_symm {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) :
    braidForm x y = braidForm y x := by
  unfold braidForm
  rw [mul_comm x y]
  abel

/-- The braiding pairing is additive in the right argument: `B(x, y · z) = B(x, y) + B(x, z)`. -/
theorem braid_mul_right {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y z : MetricCarrier phases product h) :
    braidForm x (y * z) = braidForm x y + braidForm x z := by
  have hspec := metric_spec h
  have hden : 0 < den phases := hspec.2.1
  rw [braidForm_eq_mk_braid, braidForm_eq_mk_braid, braidForm_eq_mk_braid, mul_val]
  have hbm := (((hspec.2.2.2 x.val.val x.val.isLt).2.2.2.2 y.val.val y.val.isLt).2.2
    z.val.val z.val.isLt).2
  rw [hbm, mk_nat_mod_div_eq hden, Nat.cast_add, add_div, QuotientAddGroup.mk_add]

theorem braid_one_right {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x : MetricCarrier phases product h) :
    braidForm x 1 = 0 := by
  unfold braidForm
  rw [mul_one, theta_one]
  abel

theorem braid_inv_right {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x y : MetricCarrier phases product h) :
    braidForm x y⁻¹ = -braidForm x y := by
  have hsum : braidForm x y + braidForm x y⁻¹ = 0 := by
    rw [← braid_mul_right, mul_inv_cancel, braid_one_right]
  exact eq_neg_of_add_eq_zero_right hsum

/-- The braiding pairing is nondegenerate: every nontrivial element braids nontrivially
with some element. -/
theorem braid_nondegenerate {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    (x : MetricCarrier phases product h) (hx : x ≠ 1) :
    ∃ y : MetricCarrier phases product h, braidForm x y ≠ 0 := by
  have hx0 : x.val.val ≠ 0 := by
    intro h0
    apply hx
    apply MetricCarrier.ext
    apply Fin.ext
    exact h0
  rcases ((metric_spec h).2.2.2 x.val.val x.val.isLt).2.2.2.1 with hzero | ⟨y, hy, hne⟩
  · exact absurd hzero hx0
  · refine ⟨⟨⟨y, hy⟩⟩, ?_⟩
    intro hzero
    exact hne ((braidForm_eq_zero_iff x ⟨⟨y, hy⟩⟩).mp hzero)

end QuadraticForm

section LagrangianSubgroup

private theorem lagrangian_spec {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {labels : List Nat}
    (hl : WeylLib.MetricGroup.lagrangian phases product labels = true) :
    0 ∈ labels ∧
    labels.Nodup ∧
    labels.length ^ 2 = phases.size ∧
    (∀ a ∈ labels, a < phases.size ∧ spin phases a = 0 ∧
      ∀ b ∈ labels, op product a b ∈ labels) ∧
    (∀ i < phases.size, (i ∈ labels ↔ ∀ a ∈ labels, braid phases product a i = 0)) := by
  have hl' :
      (labels.contains 0 && labels.eraseDups.length == labels.length &&
       labels.length ^ 2 == phases.size &&
       (labels.all fun a => a < phases.size && spin phases a == 0 &&
         labels.all fun b => labels.contains (op product a b)) &&
       (List.range phases.size).all fun i =>
         labels.contains i == labels.all (fun a => braid phases product a i == 0)) = true := hl
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true,
    List.mem_range] at hl'
  rcases hl' with ⟨⟨⟨⟨h0, hnd⟩, hsq⟩, hbos⟩, horth⟩
  refine ⟨List.mem_of_elem_eq_true h0, nodup_of_length_eraseDups hnd, hsq, ?_, ?_⟩
  · intro a ha
    rcases hbos a ha with ⟨⟨hlt, hsp⟩, hmul⟩
    exact ⟨hlt, hsp, fun b hb => List.mem_of_elem_eq_true (hmul b hb)⟩
  · intro i hi
    have heq := horth i hi
    constructor
    · intro him a ha
      have htrue : labels.all (fun a => braid phases product a i == 0) = true :=
        heq.symm.trans (List.elem_eq_true_of_mem him)
      exact beq_iff_eq.mp (List.all_eq_true.mp htrue a ha)
    · intro hall
      have htrue : labels.all (fun a => braid phases product a i == 0) = true :=
        List.all_eq_true.mpr fun a ha => beq_iff_eq.mpr (hall a ha)
      exact List.mem_of_elem_eq_true (heq.trans htrue)

/-- Construct an actual Mathlib `Subgroup` from a validated Lagrangian label list. -/
noncomputable def lagrangianSubgroup {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    (h : WeylLib.MetricGroup.metric phases product = true)
    {labels : List Nat}
    (hl : WeylLib.MetricGroup.lagrangian phases product labels = true) :
    Subgroup (MetricCarrier phases product h) where
  carrier := { x | x.val.val ∈ labels }
  one_mem' := (lagrangian_spec hl).1
  mul_mem' {x y} hx hy := ((lagrangian_spec hl).2.2.2.1 x.val.val hx).2.2 y.val.val hy
  inv_mem' {x} hx := by
    have hspec := lagrangian_spec hl
    apply (hspec.2.2.2.2 x⁻¹.val.val x⁻¹.val.isLt).mpr
    intro a ha
    have ha_lt : a < phases.size := (hspec.2.2.2.1 a ha).1
    let a' : MetricCarrier phases product h := ⟨⟨a, ha_lt⟩⟩
    have hax : braid phases product a x.val.val = 0 :=
      (hspec.2.2.2.2 x.val.val x.val.isLt).mp hx a ha
    have hbf : braidForm a' x = 0 := (braidForm_eq_zero_iff a' x).mpr hax
    have hbf_inv : braidForm a' x⁻¹ = 0 := by
      rw [braid_inv_right, hbf, neg_zero]
    exact (braidForm_eq_zero_iff a' x⁻¹).mp hbf_inv

@[simp]
theorem mem_lagrangianSubgroup {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true}
    (x : MetricCarrier phases product h) :
    x ∈ lagrangianSubgroup h hl ↔ x.val.val ∈ labels :=
  Iff.rfl

instance instDecidablePredMemLagrangian {phases : Array (Nat × Nat)}
    {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true} :
    DecidablePred (· ∈ lagrangianSubgroup h hl) :=
  fun x => decidable_of_iff (x.val.val ∈ labels) Iff.rfl

/-- Every element of a Lagrangian subgroup is bosonic: `θ(x) = 0`. -/
theorem lagrangian_bosonic {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true}
    {x : MetricCarrier phases product h} (hx : x ∈ lagrangianSubgroup h hl) :
    theta x = 0 := by
  unfold theta
  rw [((lagrangian_spec hl).2.2.2.1 x.val.val hx).2.1]
  simp only [Nat.cast_zero, zero_div]
  rfl

/-- A Lagrangian subgroup equals its orthogonal complement under the braiding form:
`x ∈ L ↔ ∀ a ∈ L, B(a, x) = 0`. -/
theorem lagrangian_self_orthogonal {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true}
    (x : MetricCarrier phases product h) :
    x ∈ lagrangianSubgroup h hl ↔ ∀ a ∈ lagrangianSubgroup h hl, braidForm a x = 0 := by
  have hspec := lagrangian_spec hl
  rw [mem_lagrangianSubgroup, hspec.2.2.2.2 x.val.val x.val.isLt]
  constructor
  · intro hall a ha
    exact (braidForm_eq_zero_iff a x).mpr (hall a.val.val ha)
  · intro hall a ha
    have ha_lt : a < phases.size := (hspec.2.2.2.1 a ha).1
    exact (braidForm_eq_zero_iff ⟨⟨a, ha_lt⟩⟩ x).mp (hall ⟨⟨a, ha_lt⟩⟩ ha)

/-- Cardinality of the Lagrangian subgroup equals `labels.length`. -/
theorem lagrangian_card {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true} :
    Fintype.card (lagrangianSubgroup h hl) = labels.length := by
  have hspec := lagrangian_spec hl
  let f : Fin labels.length → lagrangianSubgroup h hl := fun i =>
    ⟨⟨⟨labels[i.val], (hspec.2.2.2.1 labels[i.val] (List.getElem_mem i.isLt)).1⟩⟩,
      List.getElem_mem i.isLt⟩
  have hbij : Function.Bijective f := by
    constructor
    · intro i j hij
      have hval : labels[i.val] = labels[j.val] :=
        congrArg (fun p : lagrangianSubgroup h hl => p.val.val.val) hij
      exact Fin.ext (hspec.2.1.eq_of_getElem_eq i.isLt j.isLt hval)
    · rintro ⟨x, hx⟩
      obtain ⟨i, hi, hget⟩ := List.mem_iff_getElem.mp hx
      refine ⟨⟨i, hi⟩, ?_⟩
      apply Subtype.ext
      apply MetricCarrier.ext
      apply Fin.ext
      exact hget
  rw [Fintype.card_congr (Equiv.ofBijective f hbij).symm, Fintype.card_fin]

/-- A Lagrangian subgroup has order squared equal to the order of the ambient metric group:
`|L|² = |G|`. -/
theorem lagrangian_card_sq {phases : Array (Nat × Nat)} {product : Array (Array Nat)}
    {h : WeylLib.MetricGroup.metric phases product = true}
    {labels : List Nat}
    {hl : WeylLib.MetricGroup.lagrangian phases product labels = true} :
    Fintype.card (lagrangianSubgroup h hl) ^ 2 =
      Fintype.card (MetricCarrier phases product h) := by
  rw [lagrangian_card, card_carrier]
  exact (lagrangian_spec hl).2.2.1

end LagrangianSubgroup

end WeylLib.MetricGroupBridge
