import Physlib.CondensedMatter.Crystal.PeriodicGraph
import Physlib.CondensedMatter.Crystal.Symmetry.Basic
import PhyslibAlpha.QuantumMechanics.AngularMomentum.SixJ
import PhyslibAlpha.QuantumMechanics.AngularMomentum.WignerEckartNormalized
import PhyslibAlpha.CondensedMatter.Crystal.Brillouin
import PhyslibAlpha.CondensedMatter.Crystal.PointGroup.Basic
import Mathlib.RingTheory.MvPolynomial.Ideal
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.CliffordAlgebra.Conjugation
import Physlib.Relativity.PauliMatrices.Basic
import Mathlib.Algebra.Star.BigOperators
import Mathlib.Algebra.GroupWithZero.Units.Fintype

/-
Core metatheory of `λ_Weyl` (DESIGN.md Appendix C.7):
1. Theorem 5 (`Exact` Non-interference): expressions whose static epistemic grade is
   empty cannot depend on epistemic inputs (e.g. Padé extrapolation or neural oracles),
   including across division (`Div`).
2. Strict-index parity soundness with `Parity.mixed`: scaling by a general complex
   scalar breaks `𝒯`-parity to `mixed`, which is rejected by time-reversal invariance
   and cannot be laundered through `none` in strict addition.
3. Pauli bicharacter `T-Mul` Hermiticity soundness (`herm_product`).

All proofs use only Lean's standard kernel and foundational axioms.
-/

namespace WeylLib.Metatheory

/-! ### 1. Theorem 5: `Exact` Non-Interference for Graded Expressions -/

/-- Epistemic source identifier. -/
abbrev EpiSrc := Nat

/-- Core expression fragment with exact constants, epistemic inputs, arithmetic, and `Est`. -/
inductive CoreExpr where
  | var (i : Nat)
  | sumRange (n : Nat) (body : CoreExpr)
  | prodRange (n : Nat) (body : CoreExpr)
  | letE (value body : CoreExpr)
  | weaken (sources : List EpiSrc) (body : CoreExpr)
  | exactConst (v : Int)
  | epiInput (src : EpiSrc)
  | add (a b : CoreExpr)
  | mul (a b : CoreExpr)
  | div (a b : CoreExpr)
  | est (src : EpiSrc) (e : CoreExpr)
  deriving DecidableEq, Repr

/-- Static epistemic source set synthesized by `λ_Weyl` (`⊕`, `⊛`, `Div`, `Est`). -/
def epiOf : CoreExpr → List EpiSrc
  | .var _ => []
  | .sumRange _ b | .prodRange _ b => epiOf b
  | .letE v b => epiOf v ++ epiOf b
  | .weaken ss b => epiOf b ++ ss
  | .exactConst _ => []
  | .epiInput s => [s]
  | .add a b => epiOf a ++ epiOf b
  | .mul a b => epiOf a ++ epiOf b
  | .div a b => epiOf a ++ epiOf b
  | .est s e => s :: epiOf e

/-- Operational semantics parameterized by an epistemic oracle `oracle : EpiSrc → Int`. -/
def evalWith (oracle : EpiSrc → Int) (env : Nat → Int) : CoreExpr → Int
  | .var i => env i
  | .sumRange n b => ∑ i ∈ Finset.range n, evalWith oracle (fun j => j.casesOn (i : Int) env) b
  | .prodRange n b => ∏ i ∈ Finset.range n, evalWith oracle (fun j => j.casesOn (i : Int) env) b
  | .letE v b => evalWith oracle (fun i => i.casesOn (evalWith oracle env v) env) b
  | .weaken _ b => evalWith oracle env b
  | .exactConst v => v
  | .epiInput s => oracle s
  | .add a b => evalWith oracle env a + evalWith oracle env b
  | .mul a b => evalWith oracle env a * evalWith oracle env b
  | .div a b => evalWith oracle env a / evalWith oracle env b
  | .est s _ => oracle s

def eval (oracle : EpiSrc → Int) := evalWith oracle (fun _ => 0)

/-- Theorem 5 (`Exact` Non-Interference):
    If an expression has empty static epistemic grade (`epiOf e = []`), its denotation
    is identical under any two epistemic oracles `o₁` and `o₂`. -/
theorem exact_noninterference_env (e : CoreExpr) (o₁ o₂ : EpiSrc → Int)
    (env : Nat → Int) (h : epiOf e = []) : evalWith o₁ env e = evalWith o₂ env e := by
  induction e generalizing env with
  | var => rfl
  | sumRange n b ih => exact Finset.sum_congr rfl fun _ _ => ih _ h
  | prodRange n b ih => exact Finset.prod_congr rfl fun _ _ => ih _ h
  | letE v b ihv ihb =>
    simp [epiOf] at h
    simp only [evalWith, ihv env h.1]
    exact ihb _ h.2
  | weaken ss b ih => exact ih env (List.append_eq_nil_iff.mp h).1
  | exactConst v => rfl
  | epiInput s => simp [epiOf] at h
  | add a b iha ihb =>
    simp [epiOf] at h
    simp [evalWith, iha env h.1, ihb env h.2]
  | mul a b iha ihb =>
    simp [epiOf] at h
    simp [evalWith, iha env h.1, ihb env h.2]
  | div a b iha ihb =>
    simp [epiOf] at h
    simp [evalWith, iha env h.1, ihb env h.2]
  | est s e _ => simp [epiOf] at h

theorem exact_noninterference (e : CoreExpr) (o₁ o₂ : EpiSrc → Int)
    (h : epiOf e = []) : eval o₁ e = eval o₂ e :=
  exact_noninterference_env e o₁ o₂ _ h

/-! ### 2. Strict-Index Parity Soundness (`Parity.mixed`) -/

section Truncation

variable {σ R : Type*} [CommRing R]

noncomputable def truncIdeal (generators : Set (σ →₀ ℕ)) : Ideal (MvPolynomial σ R) :=
  Ideal.span ((fun m => MvPolynomial.monomial m (1 : R)) '' generators)

theorem truncIdeal_join (s t : Set (σ →₀ ℕ)) :
    truncIdeal (R := R) (s ∪ t) = truncIdeal s ⊔ truncIdeal t := by
  simp [truncIdeal, Set.image_union, Ideal.span_union]

theorem truncIdeal_meet (s t : Set (σ →₀ ℕ)) :
    truncIdeal (R := R) (Set.image2 (· ⊔ ·) s t) = truncIdeal s ⊓ truncIdeal t := by
  ext p
  simp only [truncIdeal, Submodule.mem_inf, MvPolynomial.mem_ideal_span_monomial_image,
    Set.mem_image2, sup_le_iff]
  constructor
  · intro h
    constructor <;> intro d hd <;> obtain ⟨_, ⟨a, ha, b, hb, rfl⟩, hab⟩ := h d hd
    · exact ⟨a, ha, le_sup_left.trans hab⟩
    · exact ⟨b, hb, le_sup_right.trans hab⟩
  · rintro ⟨hs, ht⟩ d hd
    obtain ⟨a, ha, h1⟩ := hs d hd
    obtain ⟨b, hb, h2⟩ := ht d hd
    exact ⟨a ⊔ b, ⟨a, ha, b, hb, rfl⟩, sup_le h1 h2⟩

theorem truncIdeal_product (s t : Set (σ →₀ ℕ)) :
    truncIdeal (R := R) (Set.image2 (· + ·) s t) = truncIdeal s * truncIdeal t := by
  unfold truncIdeal
  rw [Ideal.span_mul_span]
  congr 1
  ext p
  simp only [Set.mem_image, Set.mem_image2, Set.mem_mul]
  constructor
  · rintro ⟨_, ⟨a, ha, b, hb, rfl⟩, rfl⟩
    exact ⟨_, ⟨a, ha, rfl⟩, _, ⟨b, hb, rfl⟩, by simp⟩
  · rintro ⟨_, ⟨a, ha, rfl⟩, _, ⟨b, hb, rfl⟩, rfl⟩
    exact ⟨_, ⟨a, ha, b, hb, rfl⟩, by simp⟩

theorem truncIdeal_distrib (s t u : Set (σ →₀ ℕ)) :
    truncIdeal (R := R) s ⊓ (truncIdeal t ⊔ truncIdeal u) =
      (truncIdeal s ⊓ truncIdeal t) ⊔ (truncIdeal s ⊓ truncIdeal u) := by
  rw [← truncIdeal_join, ← truncIdeal_meet, Set.image2_union_right, truncIdeal_join,
    truncIdeal_meet, truncIdeal_meet]

theorem remainder_add_sound {I J : Ideal R} {a b x y : R}
    (hx : x - a ∈ I) (hy : y - b ∈ J) : x + y - (a + b) ∈ I ⊔ J := by
  rw [show x + y - (a + b) = (x - a) + (y - b) by abel]
  exact Submodule.add_mem_sup hx hy

def mulRemainder (I J S T : Ideal R) := I * T ⊔ J * S ⊔ I * J

theorem mulRemainder_mono {I J S T I' J' S' T' : Ideal R}
    (hi : I ≤ I') (hj : J ≤ J') (hs : S ≤ S') (ht : T ≤ T') :
    mulRemainder I J S T ≤ mulRemainder I' J' S' T' :=
  sup_le_sup (sup_le_sup (mul_le_mul' hi ht) (mul_le_mul' hj hs)) (mul_le_mul' hi hj)

theorem mulRemainder_assoc (I J K S T U : Ideal R) :
    mulRemainder (mulRemainder I J S T) K (S * T) U =
      mulRemainder I (mulRemainder J K T U) S (T * U) := by
  simp only [mulRemainder, Ideal.sup_mul, Ideal.mul_sup, mul_assoc, mul_left_comm, mul_comm,
    sup_assoc, sup_left_comm, sup_comm]

theorem mulRemainder_distrib (I J K S T U : Ideal R) :
    mulRemainder I (J ⊔ K) S (T ⊔ U) =
      mulRemainder I J S T ⊔ mulRemainder I K S U := by
  simp only [mulRemainder, Ideal.sup_mul, Ideal.mul_sup, mul_assoc, mul_left_comm, mul_comm,
    sup_assoc, sup_left_comm, sup_comm]

theorem mulRemainder_units (I J : Ideal R) : mulRemainder I J ⊤ ⊤ = I ⊔ J := by
  simp [mulRemainder]
  exact Ideal.mul_le_inf.trans (inf_le_left.trans le_sup_left)

theorem remainder_mul_sound {I J S T : Ideal R} {a b x y : R}
    (hx : x - a ∈ I) (hy : y - b ∈ J) (ha : a ∈ S) (hb : b ∈ T) :
    x * y - a * b ∈ mulRemainder I J S T := by
  have first := Ideal.mul_mem_mul hx hb
  have second := Ideal.mul_mem_mul hy ha
  have both := Ideal.mul_mem_mul hx hy
  have err : x * y - a * b = ((x - a) * b + (y - b) * a) + (x - a) * (y - b) := by ring
  rw [err]
  exact Submodule.add_mem_sup (Submodule.add_mem_sup first second) both

theorem matrix_remainder_mul {n : Type*} [Fintype n] {I J S T : Ideal R}
    {a b x y : Matrix n n R} (hx : ∀ i j, x i j - a i j ∈ I)
    (hy : ∀ i j, y i j - b i j ∈ J) (ha : ∀ i j, a i j ∈ S) (hb : ∀ i j, b i j ∈ T) :
    ∀ i j, (x * y) i j - (a * b) i j ∈ mulRemainder I J S T := by
  intro i j
  rw [Matrix.mul_apply, Matrix.mul_apply, ← Finset.sum_sub_distrib]
  exact (mulRemainder I J S T).sum_mem fun k _ =>
    remainder_mul_sound (hx i k) (hy k j) (ha i k) (hb k j)

end Truncation

inductive Parity where
  | even
  | odd
  | mixed
  deriving DecidableEq, Repr

/-- `check_strict_add` parity combination (`crates/weyl-types/src/rules.rs`). -/
def addParity : Option Parity → Option Parity → Option (Option Parity)
  | some .mixed, some .even => none
  | some .mixed, some .odd => none
  | some .even, some .mixed => none
  | some .odd, some .mixed => none
  | some .even, some .odd => none
  | some .odd, some .even => none
  | some a, some _ => some (some a)
  | some a, none => some (some a)
  | none, some b => some (some b)
  | none, none => some none

/-- `T-Scale` on `t_parity` for general complex scaling (`a + bi`). -/
def scaleComplexParity (_ : Option Parity) : Option Parity := some .mixed

/-- `check_symmetry_invariance` for a symmetry group containing time reversal `𝒯`. -/
def tInvariant : Option Parity → Bool
  | some .odd => false
  | some .mixed => false
  | some .even => true
  | none => true

/-- Transitivity: adding `even` with `none` cannot launder `even` into `none` so that
    a subsequent addition with `odd` succeeds. -/
theorem no_parity_laundering :
    ∀ ab, addParity (some .even) none = some ab → addParity ab (some .odd) = none := by
  intro ab h
  simp [addParity] at h
  subst h
  rfl

/-- Soundness: scaling any operator by a general complex scalar breaks `𝒯`-invariance. -/
theorem complex_scale_breaks_t_invariance (p : Option Parity) :
    tInvariant (scaleComplexParity p) = false := by
  rfl

section AntiunitaryTimeReversal

open scoped Matrix

/-- Action of an antiunitary time-reversal operator `𝒯 = U ∘ K` (unitary `U` composed with
complex conjugation `K`) on a linear operator `A`:
`𝒯 A 𝒯⁻¹ = U · Ā · Uᴴ`, where `Ā = A.map star` is entrywise complex conjugation. -/
def antiunitaryAction {n : Type*} [Fintype n] [DecidableEq n]
    (U A : Matrix n n ℂ) : Matrix n n ℂ :=
  U * A.map star * Uᴴ

theorem antiunitaryAction_smul {n : Type*} [Fintype n] [DecidableEq n]
    (U A : Matrix n n ℂ) (c : ℂ) :
    antiunitaryAction U (c • A) = star c • antiunitaryAction U A := by
  have hmap : (c • A).map star = star c • A.map star := by
    ext i j
    simp [star_mul, mul_comm]
  rw [antiunitaryAction, antiunitaryAction, hmap, Matrix.mul_smul, Matrix.smul_mul]

theorem antiunitaryAction_add {n : Type*} [Fintype n] [DecidableEq n]
    (U A B : Matrix n n ℂ) :
    antiunitaryAction U (A + B) = antiunitaryAction U A + antiunitaryAction U B := by
  have hmap : (A + B).map star = A.map star + B.map star := by
    ext i j
    simp
  rw [antiunitaryAction, antiunitaryAction, antiunitaryAction, hmap, Matrix.mul_add, Matrix.add_mul]

theorem antiunitaryAction_mul {n : Type*} [Fintype n] [DecidableEq n]
    {U : Matrix n n ℂ} (hU : Uᴴ * U = 1) (A B : Matrix n n ℂ) :
    antiunitaryAction U (A * B) = antiunitaryAction U A * antiunitaryAction U B := by
  have hmap : (A * B).map star = A.map star * B.map star := by
    ext i j
    simp [Matrix.mul_apply, star_sum, star_mul, mul_comm]
  unfold antiunitaryAction
  rw [hmap]
  calc
    U * (A.map star * B.map star) * Uᴴ
      = (U * A.map star) * (1 * B.map star) * Uᴴ := by
        rw [Matrix.one_mul, Matrix.mul_assoc U (A.map star) (B.map star)]
    _ = (U * A.map star) * ((Uᴴ * U) * B.map star) * Uᴴ := by rw [hU]
    _ = (U * A.map star * Uᴴ) * (U * B.map star * Uᴴ) := by simp only [Matrix.mul_assoc]

theorem antiunitaryAction_conjTranspose {n : Type*} [Fintype n] [DecidableEq n]
    (U A : Matrix n n ℂ) :
    antiunitaryAction U Aᴴ = (antiunitaryAction U A)ᴴ := by
  have hmap : Aᴴ.map star = (A.map star)ᴴ := by
    ext i j
    simp
  unfold antiunitaryAction
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    hmap, Matrix.mul_assoc]

/-- Hilbert-space semantics of `Parity` under antiunitary time reversal `𝒯 = U K`. -/
def HasTParity {n : Type*} [Fintype n] [DecidableEq n]
    (U A : Matrix n n ℂ) : Parity → Prop
  | .even => antiunitaryAction U A = A
  | .odd => antiunitaryAction U A = -A
  | .mixed => True

private theorem matrix_smul_eq_zero_left {n : Type*} {c : ℂ} {A : Matrix n n ℂ}
    (h : c • A = 0) (hA : A ≠ 0) : c = 0 := by
  by_contra hc
  apply hA
  ext i j
  have hij : c * A i j = 0 := congrFun (congrFun h i) j
  exact (mul_eq_zero.mp hij).resolve_left hc

/-- Scaling by a real scalar preserves definite `𝒯`-parity (`even`, `odd`, `mixed`). -/
theorem hasTParity_real_smul {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} {p : Parity} (hA : HasTParity U A p) (r : ℝ) :
    HasTParity U ((r : ℂ) • A) p := by
  have hr : star (r : ℂ) = (r : ℂ) := by
    simp [Complex.star_def, Complex.conj_ofReal]
  cases p with
  | even =>
    simp only [HasTParity] at hA ⊢
    rw [antiunitaryAction_smul, hr, hA]
  | odd =>
    simp only [HasTParity] at hA ⊢
    rw [antiunitaryAction_smul, hr, hA, smul_neg]
  | mixed => trivial

/-- Matching `𝒯`-parity is preserved under operator addition. -/
theorem hasTParity_add {n : Type*} [Fintype n] [DecidableEq n]
    {U A B : Matrix n n ℂ} {p : Parity}
    (hA : HasTParity U A p) (hB : HasTParity U B p) :
    HasTParity U (A + B) p := by
  cases p with
  | even =>
    simp only [HasTParity] at hA hB ⊢
    rw [antiunitaryAction_add, hA, hB]
  | odd =>
    simp only [HasTParity] at hA hB ⊢
    rw [antiunitaryAction_add, hA, hB, neg_add]
  | mixed => trivial

/-- Soundness of `addParity` with respect to antiunitary `𝒯`-parity semantics. -/
theorem addParity_sound {n : Type*} [Fintype n] [DecidableEq n]
    {U A B : Matrix n n ℂ} {p₁ p₂ q : Parity}
    (hA : HasTParity U A p₁) (hB : HasTParity U B p₂)
    (hcomb : addParity (some p₁) (some p₂) = some (some q)) :
    HasTParity U (A + B) q := by
  cases p₁ <;> cases p₂ <;> simp only [addParity, reduceCtorEq, Option.some.injEq] at hcomb
  all_goals subst hcomb; exact hasTParity_add hA hB

/-- Soundness of `tInvariant`: whenever `HasTParity U A p` and `tInvariant (some p) = true`,
`A` is genuinely `𝒯`-invariant (`antiunitaryAction U A = A`). -/
theorem tInvariant_sound {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} {p : Parity}
    (hA : HasTParity U A p) (hinv : tInvariant (some p) = true) :
    antiunitaryAction U A = A := by
  cases p with
  | even => exact hA
  | odd => simp [tInvariant] at hinv
  | mixed => simp [tInvariant] at hinv

/-- Exact characterization of when `c • A` is `𝒯`-even for a nonzero `𝒯`-even operator `A`:
precisely when `c` is real (`c.im = 0`). -/
theorem hasTParity_smul_even_iff_of_even {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} (hA : HasTParity U A .even) (hAne : A ≠ 0) (c : ℂ) :
    HasTParity U (c • A) .even ↔ c.im = 0 := by
  simp only [HasTParity] at hA ⊢
  rw [antiunitaryAction_smul, hA]
  constructor
  · intro h
    have hsub : (star c - c) • A = 0 := by
      rw [sub_smul, h, sub_self]
    have hst : star c = c := sub_eq_zero.mp (matrix_smul_eq_zero_left hsub hAne)
    have him : -c.im = c.im := by
      simpa [Complex.star_def, Complex.conj_im] using congrArg Complex.im hst
    have h2 : (2 : ℝ) * c.im = 0 := by
      rw [two_mul]
      exact add_eq_zero_iff_eq_neg.mpr him.symm
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  · intro him
    have hst : star c = c := by
      apply Complex.ext
      · simp [Complex.star_def]
      · simp [Complex.star_def, him]
    rw [hst]

/-- Exact characterization of when `c • A` is `𝒯`-odd for a nonzero `𝒯`-even operator `A`:
precisely when `c` is purely imaginary (`c.re = 0`). -/
theorem hasTParity_smul_odd_iff_of_even {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} (hA : HasTParity U A .even) (hAne : A ≠ 0) (c : ℂ) :
    HasTParity U (c • A) .odd ↔ c.re = 0 := by
  simp only [HasTParity] at hA ⊢
  rw [antiunitaryAction_smul, hA]
  constructor
  · intro h
    have hadd : (star c + c) • A = 0 := by
      rw [add_smul, h, neg_add_cancel]
    have hst : star c = -c := eq_neg_of_add_eq_zero_left (matrix_smul_eq_zero_left hadd hAne)
    have hre : c.re = -c.re := by
      simpa [Complex.star_def, Complex.conj_re, Complex.neg_re] using congrArg Complex.re hst
    have h2 : (2 : ℝ) * c.re = 0 := by
      rw [two_mul]
      exact add_eq_zero_iff_eq_neg.mpr hre
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  · intro hre
    have hst : star c = -c := by
      apply Complex.ext
      · simp [Complex.star_def, hre]
      · simp [Complex.star_def]
    rw [hst, neg_smul]

/-- Exact characterization of when `c • A` is `𝒯`-odd for a nonzero `𝒯`-odd operator `A`:
precisely when `c` is real (`c.im = 0`). -/
theorem hasTParity_smul_odd_iff_of_odd {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} (hA : HasTParity U A .odd) (hAne : A ≠ 0) (c : ℂ) :
    HasTParity U (c • A) .odd ↔ c.im = 0 := by
  simp only [HasTParity] at hA ⊢
  rw [antiunitaryAction_smul, hA, smul_neg]
  constructor
  · intro h
    have hsub : (star c - c) • A = 0 := by
      rw [sub_smul, neg_injective h, sub_self]
    have hst : star c = c := sub_eq_zero.mp (matrix_smul_eq_zero_left hsub hAne)
    have him : -c.im = c.im := by
      simpa [Complex.star_def, Complex.conj_im] using congrArg Complex.im hst
    have h2 : (2 : ℝ) * c.im = 0 := by
      rw [two_mul]
      exact add_eq_zero_iff_eq_neg.mpr him.symm
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  · intro him
    have hst : star c = c := by
      apply Complex.ext
      · simp [Complex.star_def]
      · simp [Complex.star_def, him]
    rw [hst]

/-- Exact characterization of when `c • A` is `𝒯`-even for a nonzero `𝒯`-odd operator `A`:
precisely when `c` is purely imaginary (`c.re = 0`). -/
theorem hasTParity_smul_even_iff_of_odd {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} (hA : HasTParity U A .odd) (hAne : A ≠ 0) (c : ℂ) :
    HasTParity U (c • A) .even ↔ c.re = 0 := by
  simp only [HasTParity] at hA ⊢
  rw [antiunitaryAction_smul, hA, smul_neg]
  constructor
  · intro h
    have hadd : (star c + c) • A = 0 := by
      rw [add_smul, ← h, add_neg_cancel]
    have hst : star c = -c := eq_neg_of_add_eq_zero_left (matrix_smul_eq_zero_left hadd hAne)
    have hre : c.re = -c.re := by
      simpa [Complex.star_def, Complex.conj_re, Complex.neg_re] using congrArg Complex.re hst
    have h2 : (2 : ℝ) * c.re = 0 := by
      rw [two_mul]
      exact add_eq_zero_iff_eq_neg.mpr hre
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  · intro hre
    have hst : star c = -c := by
      apply Complex.ext
      · simp [Complex.star_def, hre]
      · simp [Complex.star_def]
    rw [hst, neg_smul, neg_neg]

/-- Physical soundness of `scaleComplexParity`: scaling a nonzero definite-parity operator
(`even` or `odd`) by a genuinely complex scalar (`c.re ≠ 0` and `c.im ≠ 0`) destroys BOTH
`𝒯`-even and `𝒯`-odd parity, forcing the static type system to widen `t_parity` to `mixed`. -/
theorem hasTParity_complex_smul_breaks {n : Type*} [Fintype n] [DecidableEq n]
    {U A : Matrix n n ℂ} {p : Parity} (hp : p = .even ∨ p = .odd)
    (hA : HasTParity U A p) (hAne : A ≠ 0) {c : ℂ} (hre : c.re ≠ 0) (him : c.im ≠ 0) :
    ¬ HasTParity U (c • A) .even ∧ ¬ HasTParity U (c • A) .odd := by
  rcases hp with rfl | rfl
  · exact ⟨fun h => him ((hasTParity_smul_even_iff_of_even hA hAne c).mp h),
           fun h => hre ((hasTParity_smul_odd_iff_of_even hA hAne c).mp h)⟩
  · exact ⟨fun h => hre ((hasTParity_smul_even_iff_of_odd hA hAne c).mp h),
           fun h => him ((hasTParity_smul_odd_iff_of_odd hA hAne c).mp h)⟩

end AntiunitaryTimeReversal

/-! ### 3. Pauli Bicharacter `T-Mul` Hermiticity Soundness -/

inductive Herm where
  | herm
  | antiHerm
  | gen
  deriving DecidableEq, Repr

def hermSign : Herm → Option ℤˣ
  | .herm => some 1
  | .antiHerm => some (-1)
  | .gen => none

/-- `herm_product` in `crates/weyl-types/src/rules.rs`. -/
def hermProduct (h₁ h₂ : Herm) (eps : ℤˣ) : Herm :=
  match hermSign h₁, hermSign h₂ with
  | some s₁, some s₂ => if s₁ * s₂ * eps = 1 then .herm else .antiHerm
  | _, _ => .gen

/-- Soundness of `T-Mul` Hermiticity: if `A† = s₁ A`, `B† = s₂ B`, and `AB = ε BA`,
    then `(AB)† = B† A† = s₂ s₁ B A = (s₁ s₂ ε) (AB)`, which matches `hermProduct`. -/
theorem herm_mul_sound (h₁ h₂ : Herm) (eps : ℤˣ) (s₁ s₂ : ℤˣ)
    (hs₁ : hermSign h₁ = some s₁) (hs₂ : hermSign h₂ = some s₂) :
    hermSign (hermProduct h₁ h₂ eps) = some (s₁ * (s₂ * eps)) := by
  rcases Int.units_eq_one_or eps with rfl | rfl <;>
    cases h₁ <;> cases h₂ <;>
    simp only [hermSign, Option.some.injEq] at hs₁ hs₂ <;>
    try contradiction
  all_goals subst hs₁ hs₂; decide

abbrev PauliAxis := Fin 3

def pauliExchange {Site : Type*} [DecidableEq Site] (a b : Site × PauliAxis) : ℤˣ :=
  if a.1 = b.1 ∧ a.2 ≠ b.2 then -1 else 1

def majoranaExchange {Mode : Type*} [DecidableEq Mode] (a b : Mode) : ℤˣ :=
  if a = b then 1 else -1

structure OperatorModel (G A : Type*) [Ring A] [StarRing A] (ε : G → G → ℤˣ) where
  op : G → A
  adjoint : ∀ g, star (op g) = op g
  square : ∀ g, op g * op g = 1
  exchange : ∀ a b, op b * op a = ε a b • (op a * op b)

inductive OpExpr (G : Type*) where
  | one
  | adj (a : OpExpr G)
  | gen (g : G)
  | mul (a b : OpExpr G)
  | add (a b : OpExpr G)
  | sum {n : Nat} (body : Fin n → OpExpr G)

variable {G A : Type*} [Ring A] [StarRing A] {ε : G → G → ℤˣ}

def OpExpr.interpret (value : G → A) : OpExpr G → A
  | .one => 1
  | .adj a => star (a.interpret value)
  | .gen g => value g
  | .mul a b => a.interpret value * b.interpret value
  | .add a b => a.interpret value + b.interpret value
  | .sum f => ∑ i, (f i).interpret value

abbrev OpExpr.denote (M : OperatorModel G A ε) (e : OpExpr G) := e.interpret M.op

def OpExpr.sources : OpExpr (G ⊕ CoreExpr) → Finset EpiSrc
  | .one | .gen (.inl _) => ∅
  | .gen (.inr c) => (epiOf c).toFinset
  | .adj a => a.sources
  | .mul a b | .add a b => a.sources ∪ b.sources
  | .sum f => Finset.univ.biUnion fun i => (f i).sources

def OpExpr.evalWith (value : G → A) (oracle : EpiSrc → Int) (env : Nat → Int)
    (e : OpExpr (G ⊕ CoreExpr)) : A :=
  e.interpret (Sum.elim value fun c => (WeylLib.Metatheory.evalWith oracle env c : A))

theorem OpExpr.exact_noninterference (value : G → A) (env : Nat → Int) (o₁ o₂ : EpiSrc → Int)
    (e : OpExpr (G ⊕ CoreExpr)) (h : e.sources = ∅) :
    e.evalWith value o₁ env = e.evalWith value o₂ env := by
  induction e with
  | one => rfl
  | gen g =>
    cases g with
    | inl => rfl
    | inr c =>
      have hc : epiOf c = [] := by simpa [sources] using h
      exact congrArg (Int.cast : Int → A) (exact_noninterference_env c o₁ o₂ env hc)
  | adj a ih => exact congrArg star (ih h)
  | mul a b ia ib =>
    exact congrArg₂ (· * ·) (ia (Finset.union_eq_empty.mp h).1)
      (ib (Finset.union_eq_empty.mp h).2)
  | add a b ia ib =>
    exact congrArg₂ (· + ·) (ia (Finset.union_eq_empty.mp h).1)
      (ib (Finset.union_eq_empty.mp h).2)
  | sum f ih =>
    change (∑ i, (f i).evalWith value o₁ env) = ∑ i, (f i).evalWith value o₂ env
    apply Finset.sum_congr rfl
    intro i _
    apply ih
    exact Finset.eq_empty_of_forall_notMem fun s hs => by
      have : s ∈ (OpExpr.sum f).sources := Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ _, hs⟩
      simp [h] at this

section OperatorErrors

variable {R : Type*} [CommRing R] [StarRing R]

inductive HasRemainder (support error : G → Ideal R) : OpExpr G → Ideal R → Ideal R → Prop where
  | gen (g : G) : HasRemainder support error (.gen g) (support g) (error g)
  | one : HasRemainder support error .one ⊤ ⊥
  | add {a b S T I J} : HasRemainder support error a S I → HasRemainder support error b T J →
      HasRemainder support error (.add a b) (S ⊔ T) (I ⊔ J)
  | mul {a b S T I J} : HasRemainder support error a S I → HasRemainder support error b T J →
      HasRemainder support error (.mul a b) (S * T) (mulRemainder I J S T)
  | adj {a S T I J} : HasRemainder support error a S I →
      (∀ x ∈ S, star x ∈ T) → (∀ x ∈ I, star x ∈ J) → HasRemainder support error (.adj a) T J
  | sum {n} {f : Fin n → OpExpr G} {S I : Fin n → Ideal R} :
      (∀ i, HasRemainder support error (f i) (S i) (I i)) →
      HasRemainder support error (.sum f) (⨆ i, S i) (⨆ i, I i)
  | sub {a S T I J} : HasRemainder support error a S I → S ≤ T → I ≤ J → HasRemainder support error a T J

theorem HasRemainder.sound {n : Type*} [Fintype n] [DecidableEq n]
    {support error : G → Ideal R} (known exactOp : G → Matrix n n R)
    (generator : ∀ g i j, known g i j ∈ support g ∧ exactOp g i j - known g i j ∈ error g)
    {e S I} (d : HasRemainder support error e S I) :
    ∀ i j, e.interpret known i j ∈ S ∧ e.interpret exactOp i j - e.interpret known i j ∈ I := by
  induction d with
  | gen g => exact generator g
  | one => simp [OpExpr.interpret]
  | add _ _ ia ib =>
    intro i j
    exact ⟨Submodule.add_mem_sup (ia i j).1 (ib i j).1, remainder_add_sound (ia i j).2 (ib i j).2⟩
  | mul _ _ ia ib =>
    intro i j
    exact ⟨Submodule.sum_mem _ (fun k _ => Ideal.mul_mem_mul (ia i k).1 (ib k j).1),
      matrix_remainder_mul (fun i j => (ia i j).2) (fun i j => (ib i j).2)
        (fun i j => (ia i j).1) (fun i j => (ib i j).1) i j⟩
  | @adj a S T I J _ hs hi ih =>
    intro i j
    refine ⟨hs _ (ih j i).1, ?_⟩
    change star (a.interpret exactOp j i) - star (a.interpret known j i) ∈ J
    rw [← star_sub]
    exact hi _ (ih j i).2
  | sum _ ih =>
    intro i j
    simp only [OpExpr.interpret, Matrix.sum_apply, ← Finset.sum_sub_distrib]
    exact ⟨Submodule.sum_mem_iSup fun k => (ih k i j).1, Submodule.sum_mem_iSup fun k => (ih k i j).2⟩
  | sub _ hs hi ih => exact fun i j => ⟨hs (ih i j).1, hi (ih i j).2⟩

theorem HasRemainder.mul_inversion {S I : G → Ideal R} {a b : OpExpr G} {T J}
    (d : HasRemainder S I (.mul a b) T J) :
    ∃ U V E F, HasRemainder S I a U E ∧ HasRemainder S I b V F ∧
      U * V ≤ T ∧ mulRemainder E F U V ≤ J := by
  generalize eq : OpExpr.mul a b = e at d
  induction d with
  | mul da db _ _ => cases eq; exact ⟨_, _, _, _, da, db, le_rfl, le_rfl⟩
  | sub _ ht hj ih =>
    obtain ⟨U,V,E,F,da,db,hs,hi⟩ := ih eq
    exact ⟨U,V,E,F,da,db,hs.trans ht,hi.trans hj⟩
  | gen | one | adj | sum | add => contradiction

theorem HasRemainder.reassociate {S I : G → Ideal R} {a b c : OpExpr G} {T J}
    (d : HasRemainder S I (.mul (.mul a b) c) T J) :
    HasRemainder S I (.mul a (.mul b c)) T J := by
  obtain ⟨UV,W,EF,H,dab,dc,ht,hj⟩ := d.mul_inversion
  obtain ⟨U,V,E,F,da,db,hu,he⟩ := dab.mul_inversion
  apply (HasRemainder.mul da (.mul db dc)).sub
  · rw [← mul_assoc]; exact (mul_le_mul' hu le_rfl).trans ht
  · rw [← mulRemainder_assoc]; exact (mulRemainder_mono he le_rfl hu le_rfl).trans hj

end OperatorErrors

namespace Core

universe u

inductive Var : List (Type u) → Type u → Type (u + 1) where
  | here {Γ α} : Var (α :: Γ) α
  | there {Γ α β} : Var Γ α → Var (β :: Γ) α

abbrev Env (Γ : List (Type u)) := ∀ {α}, Var Γ α → α

def Env.cons {Γ : List (Type u)} {α} (η : Env Γ) (x : α) : Env (α :: Γ) :=
  fun {_} v => match v with
    | .here => x
    | .there i => η i

inductive Term (input : EpiSrc → Type u) : List (Type u) → Type u → Type (u + 1) where
  | var {Γ α} (v : Var Γ α) : Term input Γ α
  | const {Γ α} (x : α) : Term input Γ α
  | app {Γ α β} (f : Term input Γ (α → β)) (x : Term input Γ α) : Term input Γ β
  | lam {Γ α β} (body : Term input (α :: Γ) β) : Term input Γ (α → β)
  | letE {Γ α β} (x : Term input Γ α) (body : Term input (α :: Γ) β) : Term input Γ β
  | indexLam {Γ} {ι : Type u} {β : ι → Type u} (body : (i : ι) → Term input Γ (β i)) :
      Term input Γ ((i : ι) → β i)
  | indexApp {Γ} {ι : Type u} {β : ι → Type u} (f : Term input Γ ((i : ι) → β i)) (i : ι) :
      Term input Γ (β i)
  | estimate {Γ α β} (src : EpiSrc) (method : input src → α → β) (x : Term input Γ α) :
      Term input Γ β

variable {input : EpiSrc → Type u} {Γ : List (Type u)} {α β γ : Type u}

noncomputable def Term.eval (oracle : (s : EpiSrc) → input s) (e : Term input Γ α) : Env Γ → α :=
  Term.rec (motive := fun Δ τ _ => Env Δ → τ)
    (fun v η => η v)
    (fun x _ => x)
    (fun _ _ f x η => f η (x η))
    (fun _ body η x => body (η.cons x))
    (fun _ _ x body η => body (η.cons (x η)))
    (fun _ body η i => body i η)
    (fun _ i f η => f η i)
    (fun s method _ x η => method (oracle s) (x η)) e

inductive Sources : {Δ : List (Type u)} → {τ : Type u} → Term input Δ τ → Finset EpiSrc → Prop where
  | var {Δ τ} (v : Var Δ τ) : Sources (.var v) ∅
  | const {Δ τ} (x : τ) : Sources (Δ := Δ) (.const x) ∅
  | app {Δ α β} {f : Term input Δ (α → β)} {x s t} :
      Sources f s → Sources x t → Sources (.app f x) (s ∪ t)
  | lam {Δ α β} {body : Term input (α :: Δ) β} {s} : Sources body s → Sources (.lam body) s
  | letE {Δ α β} {x : Term input Δ α} {body : Term input (α :: Δ) β} {s t} :
      Sources x s → Sources body t → Sources (.letE x body) (s ∪ t)
  | indexLam {Δ} {ι : Type u} {β : ι → Type u} {body : (i : ι) → Term input Δ (β i)} {s} :
      (∀ i, Sources (body i) s) → Sources (.indexLam body) s
  | indexApp {Δ} {ι : Type u} {β : ι → Type u} {f : Term input Δ ((i : ι) → β i)} {s} (i : ι) :
      Sources f s → Sources (.indexApp f i) s
  | estimate {Δ α β} {x : Term input Δ α} {s} (src : EpiSrc) (method : input src → α → β) :
      Sources x s → Sources (.estimate src method x) (insert src s)
  | sub {Δ α} {x : Term input Δ α} {s t} : Sources x s → s ⊆ t → Sources x t

noncomputable def Term.reads : Term input Γ α → Set EpiSrc :=
  Term.rec (motive := fun _ _ _ => Set EpiSrc)
    (fun _ => ∅) (fun _ => ∅) (fun _ _ f x => f ∪ x) (fun _ b => b)
    (fun _ _ x b => x ∪ b) (fun _ b => ⋃ i, b i) (fun _ _ f => f)
    (fun src _ _ x => insert src x)

theorem Sources.reads {e : Term input Γ α} {s} (d : Sources e s) : e.reads ⊆ ↑s := by
  induction d with
  | var | const => exact Set.empty_subset _
  | app _ _ f x | letE _ _ f x => rw [Finset.coe_union]; exact Set.union_subset_union f x
  | lam _ b | indexApp _ _ b => exact b
  | indexLam _ b => exact Set.iUnion_subset b
  | estimate src _ _ x => rw [Finset.coe_insert]; exact Set.insert_subset_insert x
  | sub _ h ih => exact ih.trans h

theorem sources_of_reads (e : Term input Γ α) (s : Finset EpiSrc)
    (h : e.reads ⊆ ↑s) : Sources e s := by
  induction e with
  | var v => exact (Sources.var v).sub (Finset.empty_subset _)
  | const x => exact (Sources.const x).sub (Finset.empty_subset _)
  | app _ _ f x =>
    simpa using Sources.app (f (Set.subset_union_left.trans h)) (x (Set.subset_union_right.trans h))
  | lam _ b => exact .lam (b h)
  | letE _ _ x b =>
    simpa using Sources.letE (x (Set.subset_union_left.trans h)) (b (Set.subset_union_right.trans h))
  | indexLam _ b => exact .indexLam fun i => b i ((Set.subset_iUnion _ i).trans h)
  | indexApp _ i f => exact .indexApp i (f h)
  | estimate src method _ x =>
    have hs : src ∈ s := h (Set.mem_insert _ _)
    simpa only [Finset.insert_eq_of_mem hs] using
      Sources.estimate src method (x ((Set.subset_insert _ _).trans h))

theorem Sources.agree {e : Term input Γ α} {s} (d : Sources e s)
    (p q : (src : EpiSrc) → input src) (same : ∀ i ∈ s, p i = q i) (η : Env Γ) :
    e.eval p η = e.eval q η := by
  induction d with
  | var | const => rfl
  | app _ _ hf hx =>
    exact congrFun (hf (fun i hi => same i (Finset.mem_union_left _ hi)) η) _ |>.trans
      (congrArg _ (hx (fun i hi => same i (Finset.mem_union_right _ hi)) η))
  | lam _ ih => exact funext fun x => ih same (η.cons x)
  | letE _ _ hx hb =>
    change _root_.Eq (Term.eval p _ (η.cons (Term.eval p _ η))) (Term.eval q _ (η.cons (Term.eval q _ η)))
    rw [hx (fun i hi => same i (Finset.mem_union_left _ hi)) η]
    exact hb (fun i hi => same i (Finset.mem_union_right _ hi)) _
  | indexLam _ ih => exact funext fun i => ih i same η
  | indexApp i _ ih => exact congrFun (ih same η) i
  | estimate src method _ ih =>
    change method (p src) (Term.eval p _ η) = method (q src) (Term.eval q _ η)
    rw [same src (Finset.mem_insert_self ..),
      ih (fun i hi => same i (Finset.mem_insert_of_mem hi)) η]
  | sub _ subset ih => exact ih (fun i hi => same i (subset hi)) η

theorem exact_noninterference {e : Term input Γ α} (d : Sources e ∅)
    (p q : (s : EpiSrc) → input s) (η : Env Γ) : e.eval p η = e.eval q η :=
  d.agree p q (by simp) η

def Term.binary (op : α → β → γ) (x : Term input Γ α) (y : Term input Γ β) : Term input Γ γ :=
  .app (.app (.const op) x) y

theorem Sources.binary (op : α → β → γ) {x : Term input Γ α} {y : Term input Γ β} {s t}
    (dx : Sources x s) (dy : Sources y t) : Sources (Term.binary op x y) (s ∪ t) := by
  simpa [Term.binary] using Sources.app (Sources.app (.const op) dx) dy

def Term.matrixElement {κ : Type u} (pair : β → α → κ) (bra : Term input Γ β)
    (op : Term input Γ (γ → α)) (ket : Term input Γ γ) : Term input Γ κ :=
  .binary pair bra (.app op ket)

theorem Sources.matrixElement {κ : Type u} (pair : β → α → κ) {bra : Term input Γ β}
    {op : Term input Γ (γ → α)} {ket : Term input Γ γ} {s t r}
    (db : Sources bra s) (do' : Sources op t) (dk : Sources ket r) :
    Sources (Term.matrixElement pair bra op ket) (s ∪ (t ∪ r)) :=
  Sources.binary pair db (.app do' dk)

def Term.expand (method : α → β → γ) (base : Term input Γ α) (perturbation : Term input Γ β) :
    Term input Γ γ := .app (.app (.const method) base) perturbation

theorem Sources.expand (method : α → β → γ) {base : Term input Γ α} {v : Term input Γ β} {s}
    (exactBase : Sources base ∅) (dv : Sources v s) : Sources (Term.expand method base v) s := by
  simpa [Term.expand] using Sources.app (Sources.app (.const method) exactBase) dv

def Term.solve (eqs : Term input Γ (α → Prop)) : Term input Γ (Set α) :=
  .app (.const (fun P : α → Prop => {x | P x})) eqs

theorem Sources.solve {eqs : Term input Γ (α → Prop)} (exactEqs : Sources eqs ∅) :
    Sources (Term.solve eqs) ∅ := by
  simpa [Term.solve] using Sources.app (.const (fun P : α → Prop => {x | P x})) exactEqs

def Term.foldRange {ι : Type u} (indices : List ι) (op : α → α → α) (unit : α) (body : ι → Term input Γ α) :
    Term input Γ α := .app (.const (fun f : ι → α => (indices.map f).foldl op unit)) (.indexLam (β := fun _ : ι => α) body)

theorem Sources.foldRange {ι : Type u} (indices : List ι) (op : α → α → α) (unit : α)
    {body : ι → Term input Γ α} {s} (d : ∀ i, Sources (body i) s) :
    Sources (Term.foldRange indices op unit body) s := by
  simpa [Term.foldRange] using Sources.app
    (Sources.const (fun f : ι → α => (indices.map f).foldl op unit)) (Sources.indexLam (β := fun _ : ι => α) d)

end Core

inductive Exchange (ε : G → G → ℤˣ) : OpExpr G → OpExpr G → ℤˣ → Prop where
  | gen (a b) : Exchange ε (.gen a) (.gen b) (ε a b)
  | left {a c s b t} : Exchange ε a c s → Exchange ε b c t → Exchange ε (.mul a b) c (s * t)
  | right {a b s c t} : Exchange ε a b s → Exchange ε a c t → Exchange ε a (.mul b c) (s * t)
  | addLeft {a b c s} : Exchange ε a c s → Exchange ε b c s → Exchange ε (.add a b) c s
  | addRight {a b c s} : Exchange ε a b s → Exchange ε a c s → Exchange ε a (.add b c) s
  | sumLeft {n} {f : Fin n → OpExpr G} {b s} :
      (∀ i, Exchange ε (f i) b s) → Exchange ε (.sum f) b s
  | sumRight {n} {f : Fin n → OpExpr G} {a s} :
      (∀ i, Exchange ε a (f i) s) → Exchange ε a (.sum f) s

section PauliGrade

variable {Site : Type*} [Fintype Site] [DecidableEq Site]

abbrev PauliGrade (S : Type*) := S → ZMod 2 × ZMod 2

def axisGrade (g : Site × PauliAxis) : PauliGrade Site :=
  fun s => if s = g.1 then ![(1, 0), (1, 1), (0, 1)] g.2 else 0

def symplectic (a b : PauliGrade Site) : ZMod 2 :=
  ∑ s, ((a s).1 * (b s).2 + (a s).2 * (b s).1)

def exchangeSign (v : ZMod 2) : ℤˣ := if v = 0 then 1 else -1

theorem exchangeSign_add : ∀ u v, exchangeSign (u + v) = exchangeSign u * exchangeSign v := by
  decide

theorem symplectic_add_left (a b c : PauliGrade Site) :
    symplectic (a + b) c = symplectic a c + symplectic b c := by
  rw [symplectic, symplectic, symplectic, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro s _
  change ((a s).1 + (b s).1) * _ + ((a s).2 + (b s).2) * _ = _
  ring

theorem symplectic_comm (a b : PauliGrade Site) : symplectic a b = symplectic b a := by
  unfold symplectic
  apply Finset.sum_congr rfl
  intro _ _
  ring

theorem generator_exchange (a b : Site × PauliAxis) :
    exchangeSign (symplectic (axisGrade a) (axisGrade b)) = pauliExchange a b := by
  unfold symplectic
  rw [Finset.sum_eq_single a.1]
  · obtain ⟨s, i⟩ := a
    obtain ⟨t, j⟩ := b
    by_cases h : s = t
    · subst t
      simp only [axisGrade, pauliExchange, ite_true, true_and, ↓reduceIte]
      revert i j
      decide
    · simp [axisGrade, h, pauliExchange, exchangeSign]
  · intro s _ h
    simp [axisGrade, h]
  · simp

inductive WordGrade : OpExpr (Site × PauliAxis) → PauliGrade Site → Prop where
  | gen (g) : WordGrade (.gen g) (axisGrade g)
  | mul {a b u v} : WordGrade a u → WordGrade b v → WordGrade (.mul a b) (u + v)

  | add {a b u} : WordGrade a u → WordGrade b u → WordGrade (.add a b) u
  | sum {n} {f : Fin n → OpExpr (Site × PauliAxis)} {u} :
      (∀ i, WordGrade (f i) u) → WordGrade (.sum f) u

theorem WordGrade.exchange {a b u v} (da : WordGrade (Site := Site) a u) (db : WordGrade b v) :
    Exchange pauliExchange a b (exchangeSign (symplectic u v)) := by
  induction da with
  | gen g =>
    induction db with
    | gen t => rw [generator_exchange]; exact .gen _ _
    | mul _ _ ia ib =>
      rw [symplectic_comm, symplectic_add_left, exchangeSign_add]
      rw [symplectic_comm] at ia ib
      exact .right ia ib
    | add _ _ ia ib => exact .addRight ia ib
    | sum _ ih => exact .sumRight ih
  | add _ _ ia ib => exact .addLeft ia ib
  | sum _ ih => exact .sumLeft ih
  | mul _ _ ia ib =>
    rw [symplectic_add_left, exchangeSign_add]
    exact .left ia ib

end PauliGrade

section MajoranaGrade

variable {Site : Type*} [Fintype Site] [DecidableEq Site]

def majoranaPair (a b : Site → ZMod 2) : ZMod 2 :=
  (∑ i, a i) * (∑ i, b i) - ∑ i, a i * b i

theorem majoranaPair_add (a b c : Site → ZMod 2) :
    majoranaPair (a+b) c = majoranaPair a c + majoranaPair b c := by
  simp [majoranaPair, Finset.sum_add_distrib, add_mul]
  ring

theorem majoranaPair_comm (a b : Site → ZMod 2) : majoranaPair a b = majoranaPair b a := by
  simp [majoranaPair, mul_comm]

theorem majorana_generator_exchange (i j : Site) :
    exchangeSign (majoranaPair (Pi.single i 1) (Pi.single j 1)) = majoranaExchange i j := by
  classical
  by_cases h : i = j
  · subst j
    simp [majoranaPair, Pi.single_apply, exchangeSign, majoranaExchange, ite_mul]
  · simp [majoranaPair, Pi.single_apply, exchangeSign, majoranaExchange, ite_mul, h, Ne.symm h]

end MajoranaGrade

theorem Exchange.sound (M : OperatorModel G A ε) {a b s} (d : Exchange ε a b s) :
    b.denote M * a.denote M = s • (a.denote M * b.denote M) := by
  induction d with
  | gen a b => exact M.exchange a b
  | @left a c s b t _ _ ia ib =>
    simp only [OpExpr.denote, OpExpr.interpret, ← mul_assoc, ia, smul_mul_assoc]
    rw [mul_assoc, ib, mul_smul_comm, mul_smul, mul_assoc]
  | @right a b s c t _ _ ia ib =>
    simp only [OpExpr.denote, OpExpr.interpret, mul_assoc, ib, mul_smul_comm]
    rw [← mul_assoc, ia, smul_mul_assoc, smul_smul, mul_comm t s, mul_assoc]
  | @addLeft a b c s _ _ ia ib | @addRight a b c s _ _ ia ib =>
    simp [OpExpr.denote, OpExpr.interpret, add_mul, mul_add, ia, ib, smul_add]
  | @sumLeft n f b s _ ih | @sumRight n f b s _ ih =>
    simp [OpExpr.denote, OpExpr.interpret, Finset.mul_sum, Finset.sum_mul, ih, Finset.smul_sum]

def Herm.Holds (h : Herm) (a : A) : Prop :=
  ∀ s, hermSign h = some s → star a = s • a

def hermIntersect (a b : Herm) := if a = b then a else Herm.gen

inductive HasHerm (ε : G → G → ℤˣ) : OpExpr G → Herm → Prop where
  | one : HasHerm ε .one .herm
  | adj {a h} : HasHerm ε a h → HasHerm ε (.adj a) h
  | gen (g) : HasHerm ε (.gen g) .herm
  | mul {a h b k s} : HasHerm ε a h → HasHerm ε b k → Exchange ε a b s →
      HasHerm ε (.mul a b) (hermProduct h k s)
  | mulGeneral {a b h k} : HasHerm ε a h → HasHerm ε b k → HasHerm ε (.mul a b) .gen
  | add {a h b k} : HasHerm ε a h → HasHerm ε b k → HasHerm ε (.add a b) (hermIntersect h k)
  | sum {n} {f : Fin n → OpExpr G} {h} : (∀ i, HasHerm ε (f i) h) → HasHerm ε (.sum f) h
  | sub {a h} : HasHerm ε a h → HasHerm ε a .gen

theorem HasHerm.sound (M : OperatorModel G A ε) {e h} (d : HasHerm ε e h) :
    h.Holds (e.denote M) := by
  induction d with
  | one => simp [Herm.Holds, hermSign, OpExpr.denote, OpExpr.interpret]
  | adj _ ih =>
    intro s hs
    have ha := ih s hs
    rcases Int.units_eq_one_or s with rfl | rfl <;> simp_all [OpExpr.denote, OpExpr.interpret]
  | gen g => simpa [Herm.Holds, hermSign, OpExpr.denote, OpExpr.interpret] using M.adjoint g
  | @mul a h b k s _ _ ex ia ib =>
    intro u hu
    cases hh : hermSign h with
    | none => cases h <;> cases k <;> simp_all [hermProduct, hermSign]
    | some x =>
      cases hk : hermSign k with
      | none => cases h <;> cases k <;> simp_all [hermProduct, hermSign]
      | some y =>
        rw [herm_mul_sound h k s x y hh hk] at hu
        cases hu
        simp only [OpExpr.denote, OpExpr.interpret, star_mul, ia x hh, ib y hk,
          smul_mul_assoc, mul_smul_comm, ex.sound M, smul_smul, mul_comm y x, mul_assoc]
  | mulGeneral | sub => simp [Herm.Holds, hermSign]
  | @add a h b k _ _ ia ib =>
    by_cases eq : h = k
    · subst k
      intro s hs
      simp only [hermIntersect, ↓reduceIte] at hs
      simp only [OpExpr.denote, OpExpr.interpret, star_add, ia s hs, ib s hs, smul_add]
    · simp [Herm.Holds, hermIntersect, eq, hermSign]
  | sum _ ih =>
    intro s hs
    simp only [OpExpr.denote, OpExpr.interpret, star_sum, fun i => ih i s hs, Finset.smul_sum]

def OpExpr.support {Site : Type*} (site : G → Site) : OpExpr G → Set Site
  | .one => ∅
  | .gen g => {site g}
  | .adj a => a.support site
  | .add a b | .mul a b => a.support site ∪ b.support site
  | .sum f => ⋃ i, (f i).support site

def OpExpr.minimumSize (threshold : G → Nat) : OpExpr G → Nat
  | .one => 0
  | .gen g => threshold g
  | .adj a => a.minimumSize threshold
  | .mul a b | .add a b => a.minimumSize threshold ⊔ b.minimumSize threshold
  | .sum f => Finset.univ.sup fun i => (f i).minimumSize threshold

theorem OpExpr.minimumSize_le (threshold : G → Nat) (e : OpExpr G) (L : Nat) :
    e.minimumSize threshold ≤ L ↔ ∀ g ∈ e.support id, threshold g ≤ L := by
  induction e with
  | one => simp [minimumSize, support]
  | gen g => simp [minimumSize, support]
  | adj _ ih => exact ih
  | add a b ia ib | mul a b ia ib =>
    simp only [minimumSize, support, sup_le_iff, ia, ib, Set.mem_union]
    grind
  | sum f ih =>
    simp only [minimumSize, support, Finset.sup_le_iff, Finset.mem_univ, forall_const,
      ih, Set.mem_iUnion]
    grind

theorem OpExpr.support_sound {Site : Type*} (site : G → Site) (M : OperatorModel G A ε)
    (region : Set Site) (localOps : Subring A) (closed : ∀ x ∈ localOps, star x ∈ localOps)
    (localGen : ∀ g, site g ∈ region → M.op g ∈ localOps) (e : OpExpr G)
    (inside : e.support site ⊆ region) : e.denote M ∈ localOps := by
  induction e with
  | one => exact localOps.one_mem
  | gen g => exact localGen g (inside (Set.mem_singleton _))
  | adj _ ih => exact closed _ (ih inside)
  | add _ _ ia ib =>
    exact localOps.add_mem (ia (Set.subset_union_left.trans inside)) (ib (Set.subset_union_right.trans inside))
  | mul _ _ ia ib =>
    exact localOps.mul_mem (ia (Set.subset_union_left.trans inside)) (ib (Set.subset_union_right.trans inside))
  | sum f ih => exact localOps.sum_mem fun i _ => ih i ((Set.subset_iUnion _ i).trans inside)

section Sectors

variable {R : Type*} [CommSemiring R] [Algebra R A]
open scoped Pointwise

inductive HasSector (sector : G → Submodule R A) : OpExpr G → Submodule R A → Prop where
  | gen (g : G) : HasSector sector (.gen g) (sector g)
  | one : HasSector sector .one 1
  | mul {a b U V} : HasSector sector a U → HasSector sector b V → HasSector sector (.mul a b) (U * V)
  | add {a b U V} : HasSector sector a U → HasSector sector b V → HasSector sector (.add a b) (U ⊔ V)
  | sum {n} {f : Fin n → OpExpr G} {U : Fin n → Submodule R A} :
      (∀ i, HasSector sector (f i) (U i)) → HasSector sector (.sum f) (⨆ i, U i)
  | adj {a U V} : HasSector sector a U → (∀ x ∈ U, star x ∈ V) → HasSector sector (.adj a) V
  | sub {a U V} : HasSector sector a U → U ≤ V → HasSector sector a V

theorem HasSector.sound (M : OperatorModel G A ε) {sector : G → Submodule R A}
    (generators : ∀ g, M.op g ∈ sector g) {e U} (d : HasSector sector e U) : e.denote M ∈ U := by
  induction d with
  | gen g => exact generators g
  | one => exact Submodule.one_le.mp le_rfl
  | mul _ _ ia ib => exact Submodule.mul_mem_mul ia ib
  | add _ _ ia ib => exact Submodule.add_mem_sup ia ib
  | sum _ ih => exact Submodule.sum_mem _ fun i _ => Submodule.mem_iSup_of_mem i (ih i)
  | adj _ h ih => exact h _ ih
  | sub _ h ih => exact h ih

theorem HasSector.mul_inversion {sector : G → Submodule R A} {a b : OpExpr G} {T}
    (d : HasSector sector (.mul a b) T) :
    ∃ U V, HasSector sector a U ∧ HasSector sector b V ∧ U * V ≤ T := by
  generalize eq : OpExpr.mul a b = e at d
  induction d with
  | mul da db _ _ => cases eq; exact ⟨_, _, da, db, le_rfl⟩
  | sub _ ht ih =>
    obtain ⟨U,V,da,db,hs⟩ := ih eq
    exact ⟨U,V,da,db,hs.trans ht⟩
  | gen | one | adj | sum | add => contradiction

theorem HasSector.reassociate {sector : G → Submodule R A} {a b c : OpExpr G} {T}
    (d : HasSector sector (.mul (.mul a b) c) T) : HasSector sector (.mul a (.mul b c)) T := by
  obtain ⟨UV,W,dab,dc,ht⟩ := d.mul_inversion
  obtain ⟨U,V,da,db,hu⟩ := dab.mul_inversion
  apply (HasSector.mul da (.mul db dc)).sub
  rw [← mul_assoc]
  exact (Submodule.mul_le.mpr (fun _ hx _ hy => Submodule.mul_mem_mul (hu hx) hy)).trans ht

structure OperatorTyping {Site : Type*} (site : G → Site) (grade charge rep : G → Submodule R A)
    (e : OpExpr G) (U V W : Submodule R A) (h : Herm) (region : Set Site) : Prop where
  graded : HasSector grade e U
  charged : HasSector charge e V
  represented : HasSector rep e W
  adjoint : HasHerm ε e h
  supported : e.support site ⊆ region

theorem OperatorTyping.sound {Site : Type*} {site : G → Site} {grade charge rep : G → Submodule R A}
    {e : OpExpr G} {U V W : Submodule R A} {h : Herm} {region : Set Site}
    (d : OperatorTyping (ε := ε) site grade charge rep e U V W h region)
    (M : OperatorModel G A ε) (generators : ∀ g, M.op g ∈ grade g ∧ M.op g ∈ charge g ∧ M.op g ∈ rep g)
    (localOps : Subring A) (closed : ∀ x ∈ localOps, star x ∈ localOps)
    (localGen : ∀ g, site g ∈ region → M.op g ∈ localOps) :
    e.denote M ∈ U ∧ e.denote M ∈ V ∧ e.denote M ∈ W ∧ h.Holds (e.denote M) ∧ e.denote M ∈ localOps :=
  ⟨d.graded.sound M (fun g => (generators g).1), d.charged.sound M (fun g => (generators g).2.1),
   d.represented.sound M (fun g => (generators g).2.2), d.adjoint.sound M,
   e.support_sound site M region localOps closed localGen d.supported⟩

end Sectors

section Lattices

variable {ι : Type*} {B : ι → Type*} [∀ i, Ring (B i)] [∀ i, StarRing (B i)]

def OperatorModel.family (M : ∀ i, OperatorModel G (B i) ε) : OperatorModel G (∀ i, B i) ε where
  op g i := (M i).op g
  adjoint g := funext fun i => (M i).adjoint g
  square g := funext fun i => (M i).square g
  exchange a b := funext fun i => (M i).exchange a b

theorem OpExpr.interpret_at (e : OpExpr G) (v : G → ∀ i, B i) (i : ι) :
    e.interpret v i = e.interpret (fun g => v g i) := by
  induction e with
  | one | gen => rfl
  | adj _ ih => exact congrArg star ih
  | mul _ _ ia ib => exact congrArg₂ (· * ·) ia ib
  | add _ _ ia ib => exact congrArg₂ (· + ·) ia ib
  | sum _ ih => simp [interpret, Finset.sum_apply, ih]

abbrev LatticeSizes (minimum : Nat) := {L : Nat // minimum ≤ L}

variable {minimum : Nat} {Site R : Type*} [CommRing R] [StarRing R]
    {n : LatticeSizes minimum → Type*} [∀ L, Fintype (n L)] [∀ L, DecidableEq (n L)]

abbrev LatticeMatrices (n : LatticeSizes minimum → Type*) (R : Type*) :=
  (L : LatticeSizes minimum) → Matrix (n L) (n L) R

theorem operator_sound_at_size {site : G → Site} {e : OpExpr G} {h : Herm} {region : Set Site}
    {grade charge rep : G → Submodule R (LatticeMatrices n R)}
    {U V W : Submodule R (LatticeMatrices n R)} {support error : G → Ideal R} {S I : Ideal R}
    (typed : OperatorTyping (ε := ε) site grade charge rep e U V W h region)
    (truncated : HasRemainder support error e S I)
    (M : ∀ L, OperatorModel G (Matrix (n L) (n L) R) ε) (known : G → LatticeMatrices n R)
    (generators : ∀ g, (OperatorModel.family M).op g ∈ grade g ∧
      (OperatorModel.family M).op g ∈ charge g ∧ (OperatorModel.family M).op g ∈ rep g)
    (bounds : ∀ g L i j, known g L i j ∈ support g ∧ (M L).op g i j - known g L i j ∈ error g)
    (localOps : Subring (LatticeMatrices n R)) (closed : ∀ x ∈ localOps, star x ∈ localOps)
    (localGen : ∀ g, site g ∈ region → (OperatorModel.family M).op g ∈ localOps)
    (L : LatticeSizes minimum) :
    let family := e.denote (OperatorModel.family M)
    family ∈ U ∧ family ∈ V ∧ family ∈ W ∧ h.Holds (e.denote (M L)) ∧ family ∈ localOps ∧
      ∀ i j, e.interpret (fun g => known g L) i j ∈ S ∧
        e.denote (M L) i j - e.interpret (fun g => known g L) i j ∈ I := by
  obtain ⟨gu, gv, gw, herm, loc⟩ := typed.sound (OperatorModel.family M) generators localOps closed localGen
  refine ⟨gu, gv, gw, ?_, loc, truncated.sound _ _ (fun g => bounds g L)⟩
  intro s hs
  have atL := congrFun (herm s hs) L
  simpa only [OpExpr.denote, Pi.star_apply, Pi.smul_apply, OpExpr.interpret_at,
    OperatorModel.family] using atL

end Lattices

section Charges

variable {Q V : Type*} [AddCommGroup V] [Module ℂ V]
open scoped Pointwise

def channelOutput (states : Q → Submodule ℂ V) (allowed : Q → Q → Prop) (q : Q) :=
  ⨆ r : {r // allowed q r}, states r.val

def chargeSector (states : Q → Submodule ℂ V) (allowed : Q → Q → Prop) :
    Submodule ℂ (Module.End ℂ V) where
  carrier := {f | ∀ q, states q ≤ (channelOutput states allowed q).comap f}
  zero_mem' := fun _ _ _ => by simp
  add_mem' := fun hf hg q x hx => (channelOutput states allowed q).add_mem (hf q hx) (hg q hx)
  smul_mem' := fun c f hf q x hx => (channelOutput states allowed q).smul_mem c (hf q hx)

theorem chargeSector_mul (states : Q → Submodule ℂ V) (left right : Q → Q → Prop) :
    chargeSector states left * chargeSector states right ≤
      chargeSector states (fun q r => ∃ j, right q j ∧ left j r) := by
  apply Submodule.mul_le.mpr
  intro f hf g hg q x hx
  let target := channelOutput states (fun q r => ∃ j, right q j ∧ left j r) q
  have h : channelOutput states right q ≤ target.comap f := by
    apply iSup_le
    intro j
    apply le_trans (hf j.val)
    apply Submodule.comap_mono
    apply iSup_le
    intro r
    exact le_iSup (fun t : {r // ∃ j, right q j ∧ left j r} => states t.val)
      ⟨r.val, j.val, j.property, r.property⟩
  exact h (hg q hx)

end Charges

noncomputable def pauliModel : OperatorModel (Unit × PauliAxis) (Matrix (Fin 2) (Fin 2) ℂ)
    pauliExchange where
  op g := PauliMatrix.pauliMatrix (.inr g.2)
  adjoint g := PauliMatrix.pauliMatrix_selfAdjoint _
  square g := PauliMatrix.pauliMatrix_mul_self _
  exchange a b := by
    by_cases e : a.2 = b.2
    · simp [pauliExchange, e]
    · simpa [pauliExchange, e] using eq_neg_of_add_eq_zero_left
        (by simpa [KroneckerDelta.eq_zero_of_ne (Ne.symm e)] using
          PauliMatrix.pauliMatrix_anticommutator b.2 a.2)

open scoped Kronecker

noncomputable def extendPauli {S B : Type*} [DecidableEq S] [Fintype B] [DecidableEq B]
    (M : OperatorModel (S × PauliAxis) (Matrix B B ℂ) pauliExchange) :
    OperatorModel (Option S × PauliAxis) (Matrix (Fin 2 × B) (Fin 2 × B) ℂ) pauliExchange where
  op g := match g.1 with
    | none => pauliModel.op ((), g.2) ⊗ₖ (1 : Matrix B B ℂ)
    | some s => (1 : Matrix (Fin 2) (Fin 2) ℂ) ⊗ₖ M.op (s, g.2)
  adjoint := by
    rintro ⟨_ | s, a⟩ <;>
      rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_kronecker] <;>
      simp [← Matrix.star_eq_conjTranspose, M.adjoint, pauliModel.adjoint]
  square := by
    rintro ⟨_ | s, a⟩ <;>
      simp [← Matrix.mul_kronecker_mul, M.square, pauliModel.square]
  exchange := by
    rintro ⟨_ | s, a⟩ ⟨_ | t, b⟩
    · have h := pauliModel.exchange ((), a) ((), b)
      simp only [← Matrix.mul_kronecker_mul, mul_one]
      by_cases e : a = b <;> simp [pauliExchange, e] at h ⊢
      rw [h]
      ext
      simp [Matrix.kroneckerMap_apply]
    · simp [← Matrix.mul_kronecker_mul, pauliExchange]
    · simp [← Matrix.mul_kronecker_mul, pauliExchange]
    · have h := M.exchange (s, a) (t, b)
      simp only [← Matrix.mul_kronecker_mul, mul_one]
      by_cases e : s = t ∧ a ≠ b
      · simp [pauliExchange, e] at h ⊢
        rw [h]
        ext
        simp [Matrix.kroneckerMap_apply]
      · simp [pauliExchange, e] at h ⊢
        rw [h]

theorem pauli_sound {e h} (d : HasHerm pauliExchange e h) :
    h.Holds (e.denote pauliModel) := d.sound pauliModel

def OpExpr.bind {K : Type*} (replacement : G → OpExpr K) : OpExpr G → OpExpr K
  | .one => .one
  | .gen g => replacement g
  | .adj a => .adj (a.bind replacement)
  | .mul a b => .mul (a.bind replacement) (b.bind replacement)
  | .add a b => .add (a.bind replacement) (b.bind replacement)
  | .sum f => .sum fun i => (f i).bind replacement

section Substitution

variable {K R : Type*} [CommRing R] [StarRing R] [Algebra R A]
    {δ : K → K → ℤˣ} (r : G → OpExpr K)

theorem Exchange.bind (laws : ∀ a b, Exchange δ (r a) (r b) (ε a b))
    {a b s} (d : Exchange ε a b s) : Exchange δ (a.bind r) (b.bind r) s := by
  induction d with
  | gen a b => exact laws a b
  | left _ _ ia ib => exact .left ia ib
  | right _ _ ia ib => exact .right ia ib
  | addLeft _ _ ia ib => exact .addLeft ia ib
  | addRight _ _ ia ib => exact .addRight ia ib
  | sumLeft _ ih => exact .sumLeft ih
  | sumRight _ ih => exact .sumRight ih

theorem HasHerm.bind (laws : ∀ a b, Exchange δ (r a) (r b) (ε a b))
    (hr : ∀ g, HasHerm δ (r g) .herm) {a h} (d : HasHerm ε a h) : HasHerm δ (a.bind r) h := by
  induction d with
  | one => exact .one
  | gen g => exact hr g
  | adj _ ih => exact .adj ih
  | mul _ _ x ia ib => exact .mul ia ib (x.bind r laws)
  | mulGeneral _ _ ia ib => exact .mulGeneral ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | sub _ ih => exact .sub ih

theorem HasSector.bind {source : G → Submodule R A} {target : K → Submodule R A}
    (hr : ∀ g, HasSector target (r g) (source g)) {a U} (d : HasSector source a U) :
    HasSector target (a.bind r) U := by
  induction d with
  | one => exact .one
  | gen g => exact hr g
  | adj _ h ih => exact .adj ih h
  | mul _ _ ia ib => exact .mul ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | sub _ h ih => exact .sub ih h

theorem HasRemainder.bind {S I : G → Ideal R} {T J : K → Ideal R}
    (hr : ∀ g, HasRemainder T J (r g) (S g) (I g)) {a U E} (d : HasRemainder S I a U E) :
    HasRemainder T J (a.bind r) U E := by
  induction d with
  | one => exact .one
  | gen g => exact hr g
  | adj _ hs hi ih => exact .adj ih hs hi
  | mul _ _ ia ib => exact .mul ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | sub _ hs hi ih => exact .sub ih hs hi

end Substitution

def OpExpr.rename {G' : Type*} (f : G → G') : OpExpr G → OpExpr G'
  | .one => .one
  | .adj a => .adj (a.rename f)
  | .gen g => .gen (f g)
  | .mul a b => .mul (a.rename f) (b.rename f)
  | .add a b => .add (a.rename f) (b.rename f)
  | .sum body => .sum fun i => (body i).rename f

variable {G' : Type*} {ε' : G' → G' → ℤˣ} (f : G → G')
    (preserves : ∀ a b, ε' (f a) (f b) = ε a b)

include preserves in
theorem Exchange.rename {a b s} (d : Exchange ε a b s) :
    Exchange ε' (a.rename f) (b.rename f) s := by
  induction d with
  | gen a b => simpa [OpExpr.rename, preserves] using (Exchange.gen (ε := ε') (f a) (f b))
  | left _ _ ia ib => exact .left ia ib
  | right _ _ ia ib => exact .right ia ib

  | addLeft _ _ ia ib => exact .addLeft ia ib
  | addRight _ _ ia ib => exact .addRight ia ib
  | sumLeft _ ih => exact .sumLeft ih
  | sumRight _ ih => exact .sumRight ih

include preserves in
theorem HasHerm.rename {a h} (d : HasHerm ε a h) : HasHerm ε' (a.rename f) h := by
  induction d with
  | one => exact .one
  | adj _ ih => exact .adj ih
  | gen g => exact .gen _
  | mul _ _ ex ia ib => exact .mul ia ib (ex.rename f preserves)
  | mulGeneral _ _ ia ib => exact .mulGeneral ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | sub _ ih => exact .sub ih

theorem region_sum {n : Nat} {body : OpExpr G} {h} (d : HasHerm ε body h)
    (shift : Fin n → G → G') (equivariant : ∀ i a b, ε' (shift i a) (shift i b) = ε a b) :
    HasHerm ε' (.sum fun i => body.rename (shift i)) h :=
  .sum fun i => d.rename (shift i) (equivariant i)

theorem region_partition_sum {n : Nat} (size : Fin n → Nat) (body : Fin n → OpExpr G)
    (index : Fin n → Herm) (h : Herm) (d : ∀ c, HasHerm ε (body c) (index c))
    (sub : ∀ c, index c = h ∨ h = .gen)
    (shift : (c : Fin n) → Fin (size c) → G → G')
    (equivariant : ∀ c i a b, ε' (shift c i a) (shift c i b) = ε a b) :
    HasHerm ε' (.sum fun c => .sum fun i => (body c).rename (shift c i)) h := by
  apply HasHerm.sum
  intro c
  have dc := region_sum (d c) (shift c) (equivariant c)
  rcases sub c with e | rfl
  · exact e ▸ dc
  · exact .sub dc

theorem region_family_sound {minimum n : Nat} {labels ops : LatticeSizes minimum → Type*}
    [∀ L, Ring (ops L)] [∀ L, StarRing (ops L)] {sign : ∀ L, labels L → labels L → ℤˣ}
    (M : ∀ L, OperatorModel (labels L) (ops L) (sign L))
    (size : LatticeSizes minimum → Fin n → Nat) (body : Fin n → OpExpr G)
    (index : Fin n → Herm) (h : Herm) (typed : ∀ c, HasHerm ε (body c) (index c))
    (sub : ∀ c, index c = h ∨ h = .gen)
    (shift : ∀ L c, Fin (size L c) → G → labels L)
    (equivariant : ∀ L c i a b, sign L (shift L c i a) (shift L c i b) = ε a b) :
    ∀ L, h.Holds ((OpExpr.sum fun c => .sum fun i => (body c).rename (shift L c i)).denote (M L)) :=
  fun L => (region_partition_sum (size L) body index h typed sub (shift L) (equivariant L)).sound (M L)

section SymbolicGeometry

variable {R K Site : Type*} [CommRing R] [StarRing R] [Algebra R A]
    {d n : Nat} {δ : K → K → ℤˣ}

def stencilRadius (offset : G → Fin d → ℤ) (body : Fin n → OpExpr G) : Nat :=
  max 1 (Finset.univ.sup fun c => (body c).minimumSize
    (fun g => Finset.univ.sup fun a => (offset g a).natAbs))

def stableSize (offset : G → Fin d → ℤ) (body : Fin n → OpExpr G) : Nat :=
  2 * stencilRadius offset body + 1

theorem stencil_bound (offset : G → Fin d → ℤ) (body : Fin n → OpExpr G)
    (c : Fin n) (g : G) (hg : g ∈ (body c).support id) (a : Fin d) :
    (offset g a).natAbs ≤ stencilRadius offset body := by
  let extent := fun g => Finset.univ.sup fun a => (offset g a).natAbs
  have hc : (body c).minimumSize extent ≤ stencilRadius offset body :=
    le_trans (Finset.le_sup (f := fun i => (body i).minimumSize extent) (Finset.mem_univ c))
      (le_max_right _ _)
  exact (Finset.le_sup (f := fun i => (offset g i).natAbs) (Finset.mem_univ a)).trans
    (((body c).minimumSize_le extent _).mp hc g hg)

def boundaryProfile (openAxis : Fin d → Bool) (r : Nat) (width : Fin d → Nat)
    (p : Fin d → Nat) (a : Fin d) : Nat × Nat :=
  if openAxis a then (min r (p a), min r (width a - p a)) else (r,r)

def transferRow (r w v y : Nat) := if y < r then y else if w-y < r then v-(w-y) else r

theorem transferRow_spec {r w v y : Nat} (hw : 2*r+1 ≤ w) (hv : 2*r+1 ≤ v) (hy : y ≤ w) :
    transferRow r w v y ≤ v ∧ min r (transferRow r w v y) = min r y ∧
      min r (v - transferRow r w v y) = min r (w-y) := by
  unfold transferRow
  split_ifs <;> omega

theorem region_stability (openAxis : Fin d → Bool) (offset : G → Fin d → ℤ)
    (body : Fin n → OpExpr G) (w v : Fin d → Nat)
    (hw : ∀ a, stableSize offset body ≤ w a) (hv : ∀ a, stableSize offset body ≤ v a) :
    boundaryProfile openAxis (stencilRadius offset body) w '' {p | ∀ a, p a ≤ w a} =
    boundaryProfile openAxis (stencilRadius offset body) v '' {p | ∀ a, p a ≤ v a} := by
  have transport (u z : Fin d → Nat) (hu : ∀ a, stableSize offset body ≤ u a)
      (hz : ∀ a, stableSize offset body ≤ z a) :
      boundaryProfile openAxis (stencilRadius offset body) u '' {p | ∀ a, p a ≤ u a} ⊆
      boundaryProfile openAxis (stencilRadius offset body) z '' {p | ∀ a, p a ≤ z a} := by
    rintro _ ⟨p,hp,rfl⟩
    let r := stencilRadius offset body
    have h := fun a => transferRow_spec (r := r) (hu a) (hz a) (show p a ≤ u a from hp a)
    refine ⟨fun a => transferRow r (u a) (z a) (p a), fun a => (h a).1, ?_⟩
    funext a
    simp only [boundaryProfile, r, (h a).2.1, (h a).2.2]
  exact Set.Subset.antisymm (transport w v hw hv) (transport v w hv hw)

structure JointTyping (sign : G → G → ℤˣ) (site : G → Site)
    (grade charge rep : G → Submodule R A) (support error : G → Ideal R)
    (e : OpExpr G) (U V W : Submodule R A) (h : Herm) (region : Set Site) (S I : Ideal R) : Prop where
  op : OperatorTyping (ε := sign) site grade charge rep e U V W h region
  rem : HasRemainder support error e S I

variable {site : G → Site} {grade charge rep : G → Submodule R A}
    {support error : G → Ideal R} {U V W : Submodule R A} {h : Herm}
    {region : Set Site} {S I : Ideal R}

theorem JointTyping.sum {body : Fin n → OpExpr G}
    (typed : ∀ i, JointTyping ε site grade charge rep support error (body i) U V W h region S I) :
    JointTyping ε site grade charge rep support error (.sum body) U V W h region S I := by
  refine ⟨⟨.sub (.sum fun i => (typed i).op.graded) (iSup_le fun _ => le_rfl),
    .sub (.sum fun i => (typed i).op.charged) (iSup_le fun _ => le_rfl),
    .sub (.sum fun i => (typed i).op.represented) (iSup_le fun _ => le_rfl),
    .sum fun i => (typed i).op.adjoint, ?_⟩,
    .sub (.sum fun i => (typed i).rem) (iSup_le fun _ => le_rfl) (iSup_le fun _ => le_rfl)⟩
  exact Set.iUnion_subset fun i => (typed i).op.supported

theorem OpExpr.rename_bind (e : OpExpr G) (shift : G → K) :
    e.rename shift = e.bind (fun g => .gen (shift g)) := by
  induction e <;> simp_all [rename, bind]

theorem OpExpr.rename_region (e : OpExpr G) (shift : G → K) (loc : K → Site)
    (inside : e.support site ⊆ region)
    (moved : ∀ g, site g ∈ region → loc (shift g) ∈ region) :
    (e.rename shift).support loc ⊆ region := by
  induction e with
  | one => exact Set.empty_subset _
  | gen g => exact Set.singleton_subset_iff.mpr (moved g (inside (Set.mem_singleton _)))
  | adj _ ih => exact ih inside
  | add _ _ ia ib | mul _ _ ia ib =>
    exact Set.union_subset (ia (Set.subset_union_left.trans inside))
      (ib (Set.subset_union_right.trans inside))
  | sum f ih => exact Set.iUnion_subset fun i => ih i ((Set.subset_iUnion _ i).trans inside)

variable {loc : K → Site} {g' q' r' : K → Submodule R A} {s' i' : K → Ideal R}

structure Translation (sign : G → G → ℤˣ) (target : K → K → ℤˣ)
    (site : G → Site) (loc : K → Site) (region : Set Site)
    (grade charge rep : G → Submodule R A) (g' q' r' : K → Submodule R A)
    (support error : G → Ideal R) (s' i' : K → Ideal R) (shift : G → K) : Prop where
  equivariant : ∀ a b, target (shift a) (shift b) = sign a b
  localize : ∀ g, site g ∈ region → loc (shift g) ∈ region
  graded : ∀ g, g' (shift g) ≤ grade g
  charged : ∀ g, q' (shift g) ≤ charge g
  represented : ∀ g, r' (shift g) ≤ rep g
  truncated : ∀ g, s' (shift g) ≤ support g ∧ i' (shift g) ≤ error g

theorem JointTyping.translate {e : OpExpr G}
    (typed : JointTyping ε site grade charge rep support error e U V W h region S I)
    (shift : G → K)
    (t : Translation ε δ site loc region grade charge rep g' q' r' support error s' i' shift) :
    JointTyping δ loc g' q' r' s' i' (e.rename shift) U V W h region S I := by
  refine ⟨⟨?_, ?_, ?_, typed.op.adjoint.rename shift t.equivariant,
    e.rename_region shift loc typed.op.supported t.localize⟩, ?_⟩ <;> rw [OpExpr.rename_bind]
  · exact typed.op.graded.bind _ fun g => .sub (.gen _) (t.graded g)
  · exact typed.op.charged.bind _ fun g => .sub (.gen _) (t.charged g)
  · exact typed.op.represented.bind _ fun g => .sub (.gen _) (t.represented g)
  · exact typed.rem.bind _ fun g => .sub (.gen _) (t.truncated g).1 (t.truncated g).2


theorem uniform_region_typing (openAxis : Fin d → Bool) (offset : G → Fin d → ℤ)
    (body : Fin n → OpExpr G) (choose : (Fin d → Nat × Nat) → Fin n)
    (typed : ∀ p : Fin d → Nat, (∀ a, p a ≤ stableSize offset body) →
      JointTyping ε site grade charge rep support error
        (body (choose (boundaryProfile openAxis (stencilRadius offset body)
          (fun _ => stableSize offset body) p))) U V W h region S I)
    (width : Fin d → Nat) (large : ∀ a, stableSize offset body ≤ width a)
    {m : Nat} (sites : Fin m → Fin d → Nat) (inside : ∀ i a, sites i a ≤ width a)
    (shift : Fin m → G → K)
    (moves : ∀ i, Translation ε δ site loc region grade charge rep g' q' r' support error s' i' (shift i)) :
    JointTyping δ loc g' q' r' s' i'
      (.sum fun i => (body (choose (boundaryProfile openAxis (stencilRadius offset body)
        width (sites i)))).rename (shift i)) U V W h region S I := by
  apply JointTyping.sum
  intro i
  have member : boundaryProfile openAxis (stencilRadius offset body) width (sites i) ∈
      boundaryProfile openAxis (stencilRadius offset body) width '' {p | ∀ a, p a ≤ width a} :=
    ⟨sites i, inside i, rfl⟩
  rw [region_stability openAxis offset body width (fun _ => stableSize offset body)
    large (fun _ => le_rfl)] at member
  obtain ⟨p,hp,eq⟩ := member
  rw [← eq]
  exact (typed p hp).translate _ (moves i)

theorem JointTyping.sound {N : Type*} [Fintype N] [DecidableEq N]
    {gr ch rp : K → Submodule R (Matrix N N R)} {X Y Z : Submodule R (Matrix N N R)}
    {e : OpExpr K} (typed : JointTyping δ loc gr ch rp s' i' e X Y Z h region S I)
    (M : OperatorModel K (Matrix N N R) δ) (known : K → Matrix N N R)
    (generators : ∀ g, M.op g ∈ gr g ∧ M.op g ∈ ch g ∧ M.op g ∈ rp g)
    (bounds : ∀ g a b, known g a b ∈ s' g ∧ M.op g a b - known g a b ∈ i' g)
    (localOps : Subring (Matrix N N R)) (closed : ∀ x ∈ localOps, star x ∈ localOps)
    (localGen : ∀ g, loc g ∈ region → M.op g ∈ localOps) :
    e.denote M ∈ X ∧ e.denote M ∈ Y ∧ e.denote M ∈ Z ∧ h.Holds (e.denote M) ∧
    e.denote M ∈ localOps ∧ ∀ a b, e.interpret known a b ∈ S ∧
      e.denote M a b - e.interpret known a b ∈ I := by
  obtain ⟨x,y,z,adj,inside⟩ := typed.op.sound M generators localOps closed localGen
  exact ⟨x,y,z,adj,inside,typed.rem.sound known M.op bounds⟩

end SymbolicGeometry

theorem hermProduct_comm (h k : Herm) (s : ℤˣ) :
    hermProduct h k s = hermProduct k h s := by
  rcases Int.units_eq_one_or s with rfl | rfl <;> cases h <;> cases k <;> rfl

theorem hermProduct_assoc (h k l : Herm) (ab ac bc : ℤˣ) :
    hermProduct (hermProduct h k ab) l (ac * bc) =
      hermProduct h (hermProduct k l bc) (ab * ac) := by
  rcases Int.units_eq_one_or ab with rfl | rfl <;>
    rcases Int.units_eq_one_or ac with rfl | rfl <;>
    rcases Int.units_eq_one_or bc with rfl | rfl <;>
    cases h <;> cases k <;> cases l <;> rfl

theorem word_flatten_preserves {a b c : OpExpr G} {h k l ab ac bc}
    (da : HasHerm ε a h) (db : HasHerm ε b k) (dc : HasHerm ε c l)
    (eab : Exchange ε a b ab) (eac : Exchange ε a c ac) (ebc : Exchange ε b c bc) :
    HasHerm ε (.mul a (.mul b c)) (hermProduct (hermProduct h k ab) l (ac * bc)) := by
  rw [hermProduct_assoc]
  exact .mul da (.mul db dc ebc) (.right eab eac)

theorem sort_disjoint_preserves {Site : Type*} [DecidableEq Site] {a b : Site × PauliAxis}
    (apart : a.1 ≠ b.1) {h} (d : HasHerm pauliExchange (.mul (.gen a) (.gen b)) h) :
    HasHerm pauliExchange (.mul (.gen b) (.gen a)) h := by
  generalize he : OpExpr.mul (.gen a) (.gen b) = e at d
  induction d with
  | mul da db ex _ _ =>
    cases he
    cases ex
    rw [hermProduct_comm]
    apply HasHerm.mul db da
    simpa [pauliExchange, apart, Ne.symm apart] using
      (Exchange.gen (ε := pauliExchange) b a)
  | mulGeneral da db _ _ => cases he; exact .mulGeneral db da
  | sub _ ih => exact .sub (ih he)
  | one | adj | gen | add | sum => contradiction

theorem adj_inversion {e : OpExpr G} {h} (d : HasHerm ε (.adj e) h) : HasHerm ε e h := by
  generalize he : OpExpr.adj e = a at d
  induction d with
  | adj inner _ => cases he; exact inner
  | sub _ ih => exact .sub (ih he)
  | gen | mul | mulGeneral | add | sum | one => contradiction

theorem adj_eval_preserves {e : OpExpr G} {h} (d : HasHerm ε (.adj (.adj e)) h) :
    HasHerm ε e h := adj_inversion (adj_inversion d)

private theorem gen_index {g : G} {h} (d : HasHerm ε (.gen g) h) :
    h = .herm ∨ h = .gen := by
  generalize he : OpExpr.gen g = a at d
  cases d <;> simp_all

theorem square_preserves {g : G} (self : ε g g = 1) {h}
    (d : HasHerm ε (.mul (.gen g) (.gen g)) h) : HasHerm ε .one h := by
  generalize he : OpExpr.mul (.gen g) (.gen g) = a at d
  cases d with
  | mul da db ex =>
    cases he
    cases ex
    rw [self]
    rcases gen_index da with rfl | rfl <;> rcases gen_index db with rfl | rfl <;>
      first | exact .one | exact .sub .one
  | sub | mulGeneral => exact .sub .one
  | gen | add | sum | one | adj => contradiction

section Reconstruction

variable {R Site : Type*} [CommRing R] [StarRing R] [Algebra R A]
open scoped Pointwise

noncomputable def OpExpr.sectorIndex (σ : G → Submodule R A) : OpExpr G → Submodule R A
  | .gen g => σ g
  | .one => 1
  | .mul x y => x.sectorIndex σ * y.sectorIndex σ
  | .add x y => x.sectorIndex σ ⊔ y.sectorIndex σ
  | .sum f => ⨆ i, (f i).sectorIndex σ
  | .adj x => Submodule.span R (star '' (x.sectorIndex σ : Set A))

theorem HasSector.principal {σ : G → Submodule R A} {x U} (d : HasSector σ x U) :
    x.sectorIndex σ ≤ U := by
  induction d with
  | gen | one => exact le_rfl
  | mul _ _ ia ib => exact Submodule.mul_le.mpr fun _ hx _ hy => Submodule.mul_mem_mul (ia hx) (ib hy)
  | add _ _ ia ib => exact sup_le_sup ia ib
  | sum _ ih => exact iSup_mono ih
  | adj _ h ih =>
    apply Submodule.span_le.mpr
    rintro _ ⟨a, ha, rfl⟩
    exact h _ (ih ha)
  | sub _ h ih => exact ih.trans h

theorem OpExpr.sectorDerivation (σ : G → Submodule R A) (x : OpExpr G) :
    HasSector σ x (x.sectorIndex σ) := by
  induction x with
  | gen => exact .gen _
  | one => exact .one
  | mul _ _ ia ib => exact .mul ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | adj _ ih => exact .adj ih fun a ha => Submodule.subset_span ⟨a,ha,rfl⟩

noncomputable def OpExpr.bounds (s i : G → Ideal R) : OpExpr G → Ideal R × Ideal R
  | .gen g => (s g, i g)
  | .one => (⊤, ⊥)
  | .mul x y =>
    let a := x.bounds s i
    let b := y.bounds s i
    (a.1 * b.1, mulRemainder a.2 b.2 a.1 b.1)
  | .add x y => x.bounds s i ⊔ y.bounds s i
  | .sum f => (⨆ j, ((f j).bounds s i).1, ⨆ j, ((f j).bounds s i).2)
  | .adj x =>
    (Ideal.span (star '' ((x.bounds s i).1 : Set R)), Ideal.span (star '' ((x.bounds s i).2 : Set R)))

theorem HasRemainder.principal {s i : G → Ideal R} {x S I} (d : HasRemainder s i x S I) :
    x.bounds s i ≤ (S,I) := by
  induction d with
  | gen | one => exact le_rfl
  | mul _ _ ia ib => exact ⟨mul_le_mul' ia.1 ib.1, mulRemainder_mono ia.2 ib.2 ia.1 ib.1⟩
  | add _ _ ia ib => exact ⟨sup_le_sup ia.1 ib.1, sup_le_sup ia.2 ib.2⟩
  | sum _ ih => exact ⟨iSup_mono fun j => (ih j).1, iSup_mono fun j => (ih j).2⟩
  | adj _ hs hi ih =>
    constructor
    · apply Ideal.span_le.mpr
      rintro _ ⟨a,ha,rfl⟩
      exact hs _ (ih.1 ha)
    · apply Ideal.span_le.mpr
      rintro _ ⟨a,ha,rfl⟩
      exact hi _ (ih.2 ha)
  | sub _ hs hi ih => exact ⟨ih.1.trans hs, ih.2.trans hi⟩

theorem OpExpr.boundDerivation (s i : G → Ideal R) (x : OpExpr G) :
    HasRemainder s i x (x.bounds s i).1 (x.bounds s i).2 := by
  induction x with
  | gen => exact .gen _
  | one => exact .one
  | mul _ _ ia ib => exact .mul ia ib
  | add _ _ ia ib => exact .add ia ib
  | sum _ ih => exact .sum ih
  | adj _ ih =>
    apply HasRemainder.adj ih
    · exact fun a ha => Ideal.subset_span ⟨a,ha,rfl⟩
    · exact fun a ha => Ideal.subset_span ⟨a,ha,rfl⟩

def OpExpr.admits (sign : G → G → ℤˣ) : OpExpr G → Herm → Prop
  | .one | .gen _ => fun h => h = .gen ∨ h = .herm
  | .adj a => a.admits sign
  | .mul a b => fun h => h = .gen ∨ ∃ u v t, a.admits sign u ∧ b.admits sign v ∧
      Exchange sign a b t ∧ h = hermProduct u v t
  | .add a b => fun h => h = .gen ∨ ∃ u v, a.admits sign u ∧ b.admits sign v ∧ h = hermIntersect u v
  | .sum f => fun h => h = .gen ∨ ∀ j, (f j).admits sign h

theorem OpExpr.general (sign : G → G → ℤˣ) (a : OpExpr G) : HasHerm sign a .gen := by
  induction a with
  | one => exact .sub .one
  | gen => exact .sub (.gen _)
  | mul _ _ ia ib => exact .mulGeneral ia ib
  | add _ _ ia ib => exact .sub (.add ia ib)
  | adj _ ih => exact .adj ih
  | sum _ ih => exact .sum ih

theorem HasHerm.infer {x h} (d : HasHerm ε x h) : x.admits ε h := by
  induction d with
  | gen | one => exact Or.inr rfl
  | mul _ _ ex ia ib => exact Or.inr ⟨_,_,_,ia,ib,ex,rfl⟩
  | mulGeneral => exact Or.inl rfl
  | add _ _ ia ib => exact Or.inr ⟨_,_,ia,ib,rfl⟩
  | adj _ ih => exact ih
  | sum _ ih => exact Or.inr ih
  | sub _ _ =>
    suffices ∀ a : OpExpr G, a.admits ε .gen from this _
    intro a
    induction a with
    | adj _ ih => exact ih
    | _ => exact Or.inl rfl

theorem OpExpr.hermDerivation (x : OpExpr G) {h} (ok : x.admits ε h) : HasHerm ε x h := by
  induction x generalizing h with
  | adj _ ih => exact .adj (ih ok)
  | one => rcases ok with rfl | rfl; exact .sub .one; exact .one
  | gen => rcases ok with rfl | rfl; exact .sub (.gen _); exact .gen _
  | mul _ _ ia ib =>
    rcases ok with rfl | ⟨_,_,_,da,db,ex,rfl⟩
    · exact .mulGeneral (general _ _) (general _ _)
    · exact .mul (ia da) (ib db) ex
  | add _ _ ia ib =>
    rcases ok with rfl | ⟨_,_,da,db,rfl⟩
    · exact general _ _
    · exact .add (ia da) (ib db)
  | sum _ ih =>
    rcases ok with rfl | all
    · exact general _ _
    · exact .sum fun i => ih i (all i)

structure OperatorContext (G Site R A : Type*) [CommRing R] [StarRing R] [Ring A] [StarRing A]
    [Algebra R A] where
  sign : G → G → ℤˣ
  site : G → Site
  grade : G → Submodule R A
  charge : G → Submodule R A
  rep : G → Submodule R A
  support : G → Ideal R
  error : G → Ideal R

variable (Γ : OperatorContext G Site R A) {a b c d : OpExpr G}

structure IndexCheck (x y : OpExpr G) : Prop where
  graded : y.sectorIndex Γ.grade ≤ x.sectorIndex Γ.grade
  charged : y.sectorIndex Γ.charge ≤ x.sectorIndex Γ.charge
  represented : y.sectorIndex Γ.rep ≤ x.sectorIndex Γ.rep
  errors : y.bounds Γ.support Γ.error ≤ x.bounds Γ.support Γ.error
  localizes : y.support Γ.site ⊆ x.support Γ.site
  adjoint : ∀ h, x.admits Γ.sign h → y.admits Γ.sign h

variable {Γ}

theorem IndexCheck.reconstruct {U V W h region S I}
    (valid : IndexCheck Γ a b)
    (typed : JointTyping Γ.sign Γ.site Γ.grade Γ.charge Γ.rep Γ.support Γ.error a U V W h region S I) :
    JointTyping Γ.sign Γ.site Γ.grade Γ.charge Γ.rep Γ.support Γ.error b U V W h region S I := by
  have le := valid.errors.trans typed.rem.principal
  exact ⟨⟨.sub (b.sectorDerivation _) (valid.graded.trans typed.op.graded.principal),
          .sub (b.sectorDerivation _) (valid.charged.trans typed.op.charged.principal),
          .sub (b.sectorDerivation _) (valid.represented.trans typed.op.represented.principal),
          b.hermDerivation (valid.adjoint _ typed.op.adjoint.infer),
          valid.localizes.trans typed.op.supported⟩,
        .sub (b.boundDerivation _ _) le.1 le.2⟩

theorem IndexCheck.iff_preserves :
    IndexCheck Γ a b ↔ ∀ U V W h region S I,
      JointTyping Γ.sign Γ.site Γ.grade Γ.charge Γ.rep Γ.support Γ.error a U V W h region S I →
      JointTyping Γ.sign Γ.site Γ.grade Γ.charge Γ.rep Γ.support Γ.error b U V W h region S I := by
  refine ⟨fun ok _ _ _ _ _ _ _ => ok.reconstruct,fun preserves => ?_⟩
  have principal (h) (d : HasHerm Γ.sign a h) :=
    preserves (a.sectorIndex Γ.grade) (a.sectorIndex Γ.charge) (a.sectorIndex Γ.rep)
      h (a.support Γ.site) (a.bounds Γ.support Γ.error).1 (a.bounds Γ.support Γ.error).2
      ⟨⟨a.sectorDerivation _,a.sectorDerivation _,a.sectorDerivation _,d,Set.Subset.rfl⟩,
        a.boundDerivation _ _⟩
  have t := principal .gen (OpExpr.general _ _)
  exact ⟨t.op.graded.principal,t.op.charged.principal,t.op.represented.principal,
    t.rem.principal,t.op.supported,fun h ok => (principal h (a.hermDerivation ok)).op.adjoint.infer⟩

theorem IndexCheck.refl (a : OpExpr G) : IndexCheck Γ a a :=
  ⟨le_rfl,le_rfl,le_rfl,le_rfl,Set.Subset.rfl,fun _ h => h⟩

theorem IndexCheck.adj (ab : IndexCheck Γ a b) : IndexCheck Γ (.adj a) (.adj b) :=
  ⟨Submodule.span_mono (Set.image_mono ab.graded),
    Submodule.span_mono (Set.image_mono ab.charged),
    Submodule.span_mono (Set.image_mono ab.represented),
    ⟨Ideal.span_mono (Set.image_mono ab.errors.1),Ideal.span_mono (Set.image_mono ab.errors.2)⟩,
    ab.localizes, ab.adjoint⟩

theorem IndexCheck.add (ab : IndexCheck Γ a b) (cd : IndexCheck Γ c d) :
    IndexCheck Γ (.add a c) (.add b d) := by
  refine ⟨sup_le_sup ab.graded cd.graded, sup_le_sup ab.charged cd.charged,
    sup_le_sup ab.represented cd.represented, sup_le_sup ab.errors cd.errors,
    Set.union_subset_union ab.localizes cd.localizes, ?_⟩
  rintro h (rfl | ⟨u,v,hu,hv,rfl⟩)
  · exact Or.inl rfl
  · exact Or.inr ⟨u,v,ab.adjoint _ hu,cd.adjoint _ hv,rfl⟩

def KeepsExchange (sign : G → G → ℤˣ) (a c b d : OpExpr G) :=
  ∀ t, Exchange sign a c t → Exchange sign b d t

theorem IndexCheck.mul (ab : IndexCheck Γ a b) (cd : IndexCheck Γ c d)
    (signs : KeepsExchange Γ.sign a c b d) : IndexCheck Γ (.mul a c) (.mul b d) := by
  have prod {U V W Z : Submodule R A} (hu : U ≤ V) (hw : W ≤ Z) : U * W ≤ V * Z :=
    Submodule.mul_le.mpr fun _ hx _ hy => Submodule.mul_mem_mul (hu hx) (hw hy)
  refine ⟨prod ab.graded cd.graded, prod ab.charged cd.charged, prod ab.represented cd.represented,
    ⟨mul_le_mul' ab.errors.1 cd.errors.1,
     mulRemainder_mono ab.errors.2 cd.errors.2 ab.errors.1 cd.errors.1⟩,
    Set.union_subset_union ab.localizes cd.localizes, ?_⟩
  rintro h (rfl | ⟨u,v,t,hu,hv,ex,rfl⟩)
  · exact Or.inl rfl
  · exact Or.inr ⟨u,v,t,ab.adjoint _ hu,cd.adjoint _ hv,signs _ ex,rfl⟩

theorem IndexCheck.adjAdj (a : OpExpr G) : IndexCheck Γ (.adj (.adj a)) a := by
  have sectors (σ : G → Submodule R A) :
      a.sectorIndex σ ≤ (OpExpr.adj (.adj a)).sectorIndex σ := by
    intro x hx
    rw [← star_star x]
    exact Submodule.subset_span ⟨star x, Submodule.subset_span ⟨x,hx,rfl⟩,rfl⟩
  have ideals (J : Ideal R) :
      J ≤ Ideal.span (star '' (Ideal.span (star '' (J : Set R)) : Set R)) := by
    intro x hx
    rw [← star_star x]
    exact Ideal.subset_span ⟨star x, Ideal.subset_span ⟨x,hx,rfl⟩,rfl⟩
  exact ⟨sectors _,sectors _,sectors _,⟨ideals _,ideals _⟩,Set.Subset.rfl,fun _ h => h⟩

theorem IndexCheck.swap
    (g : Commute (a.sectorIndex Γ.grade) (b.sectorIndex Γ.grade))
    (q : Commute (a.sectorIndex Γ.charge) (b.sectorIndex Γ.charge))
    (r : Commute (a.sectorIndex Γ.rep) (b.sectorIndex Γ.rep))
    (signs : KeepsExchange Γ.sign a b b a) :
    IndexCheck Γ (.mul a b) (.mul b a) := by
  refine ⟨g.eq.ge,q.eq.ge,r.eq.ge,?_,?_,?_⟩
  · simp only [OpExpr.bounds, mulRemainder, mul_comm, sup_comm]
    exact le_rfl
  · simp only [OpExpr.support, Set.union_comm]
    exact Set.Subset.rfl
  · rintro h (rfl | ⟨u,v,t,hu,hv,ex,rfl⟩)
    · exact Or.inl rfl
    · exact Or.inr ⟨v,u,t,hv,hu,signs _ ex,hermProduct_comm _ _ _⟩

theorem IndexCheck.flatten
    (split : ∀ t, Exchange Γ.sign (.mul a b) c t →
      ∃ s u, Exchange Γ.sign a c s ∧ Exchange Γ.sign b c u ∧ t = s * u) :
    IndexCheck Γ (.mul (.mul a b) c) (.mul a (.mul b c)) := by
  refine ⟨?_,?_,?_,?_,?_,?_⟩
  · exact ((OpExpr.mul (.mul a b) c).sectorDerivation _).reassociate.principal
  · exact ((OpExpr.mul (.mul a b) c).sectorDerivation _).reassociate.principal
  · exact ((OpExpr.mul (.mul a b) c).sectorDerivation _).reassociate.principal
  · exact ((OpExpr.mul (.mul a b) c).boundDerivation _ _).reassociate.principal
  · simp [OpExpr.support, Set.union_assoc]
  · rintro h (rfl | ⟨u,v,t,hu,hv,ex,rfl⟩)
    · exact Or.inl rfl
    obtain ⟨s,w,ac,bc,rfl⟩ := split t ex
    rcases hu with rfl | ⟨i,j,k,hi,hj,ab,rfl⟩
    · exact Or.inl rfl
    · exact (word_flatten_preserves (a.hermDerivation hi) (b.hermDerivation hj)
        (c.hermDerivation hv) ab ac bc).infer

end Reconstruction

namespace PauliRewrite

universe w

variable {B : Type w} [Ring B] [StarRing B] [Algebra ℂ B] [StarModule ℂ B]

def bracket (anti : Bool) (a b : B) := if anti then a * b + b * a else a * b - b * a

theorem bracket_sym (anti : Bool) (a b : B) :
    bracket anti a b = (if anti then bracket anti b a else -bracket anti b a) := by
  cases anti <;> simp [bracket, add_comm]

theorem bracket_phase (anti : Bool) (a b : B) (z : ℂ) :
    bracket anti (z • a) b = z • bracket anti a b ∧
    bracket anti a (z • b) = z • bracket anti a b := by
  cases anti <;> simp [bracket, Algebra.smul_mul_assoc, Algebra.mul_smul_comm, smul_add, smul_sub]

theorem adj_bracket (anti : Bool) (a b : B) :
    star (bracket anti a b) = bracket anti (star b) (star a) := by
  cases anti <;> simp [bracket]

theorem adj_word (w : List B) : star w.prod = (w.reverse.map star).prod := by
  induction w with
  | nil => simp
  | cons a w ih => simp [ih]

theorem comm_eval {a b : OpExpr G} {s} (M : OperatorModel G A ε) (d : Exchange ε a b s) :
    (if s = -1 then a.denote M * b.denote M + b.denote M * a.denote M
     else a.denote M * b.denote M - b.denote M * a.denote M) = 0 := by
  rcases Int.units_eq_one_or s with rfl | rfl <;> simp [d.sound M]

theorem pauli_mul (a b : Fin 3) :
    PauliMatrix.pauliMatrix (.inr a) * PauliMatrix.pauliMatrix (.inr b) =
    if a = b then 1 else
      (if b = a + 1 then Complex.I else -Complex.I) • PauliMatrix.pauliMatrix (.inr (-(a + b))) := by
  have hv (l : Fin 3) :
      PauliMatrix.vectorMatrix (Pi.single l 1) = PauliMatrix.pauliMatrix (.inr l) := by
    simp [PauliMatrix.vectorMatrix, Pi.single_apply]
  rw [← hv a, ← hv b, PauliMatrix.vectorMatrix_mul_vectorMatrix]
  fin_cases a <;> fin_cases b <;>
    simp [PauliMatrix.vectorMatrix, dotProduct, cross_apply, Fin.sum_univ_three, Pi.single_apply] <;>
    rfl

theorem adj_phase (n : Nat) (a : B) :
    star (Complex.I ^ n • a) = (-Complex.I) ^ n • star a := by simp [star_smul]

theorem phase_flatten (n m : Nat) (a : B) :
    Complex.I ^ n • (Complex.I ^ m • a) = Complex.I ^ ((n + m) % 4) • a := by
  rw [← Complex.I_pow_eq_pow_mod, pow_add, mul_smul]

theorem phase_pull (w v : List B) (z : ℂ) (a : B) :
    (w ++ (z • a) :: v).prod = z • (w ++ a :: v).prod := by
  simp [Algebra.smul_mul_assoc, Algebra.mul_smul_comm]

theorem word_flatten (l m r : List B) :
    (l ++ m.prod :: r).prod = (l ++ m ++ r).prod := by simp [mul_assoc]

theorem zero_absorb (l r : List B) (anti : Bool) (a : B) (z : ℂ) :
    (l ++ 0 :: r).prod = 0 ∧ bracket anti 0 a = 0 ∧ bracket anti a 0 = 0 ∧
    star (0 : B) = 0 ∧ z • (0 : B) = 0 := by
  cases anti <;> simp [bracket]

inductive WordExpr (B X : Type*) where
  | atom (a : B)
  | var (x : X)
  | scale (n : Nat) (x : WordExpr B X)
  | mul (x y : WordExpr B X)
  | adj (x : WordExpr B X)
  | bracket (anti : Bool) (x y : WordExpr B X)

namespace WordExpr

variable {X : Type*}

noncomputable def eval (η : X → B) : WordExpr B X → B
  | .atom a => a
  | .var x => η x
  | .scale n x => Complex.I ^ n • x.eval η
  | .mul x y => x.eval η * y.eval η
  | .adj x => star (x.eval η)
  | .bracket anti x y => PauliRewrite.bracket anti (x.eval η) (y.eval η)

def inputs : WordExpr B X → Set X
  | .atom _ => ∅
  | .var x => {x}
  | .scale _ x | .adj x => x.inputs
  | .mul x y | .bracket _ x y => x.inputs ∪ y.inputs

inductive Step : WordExpr B X → WordExpr B X → Prop where
  | mulAtom (a b : B) : Step (.mul (.atom a) (.atom b)) (.atom (a * b))
  | mulPhased (a b c : B) (n : Nat) : a * b = Complex.I ^ n • c →
      Step (.mul (.atom a) (.atom b)) (.scale n (.atom c))
  | phaseOne (x) : Step (.scale 0 x) x
  | unitLeft (x) : Step (.mul (.atom 1) x) x
  | unitRight (x) : Step (.mul x (.atom 1)) x
  | swap (a b : B) : Commute a b → Step (.mul (.atom a) (.atom b)) (.mul (.atom b) (.atom a))
  | flatten (x y z) : Step (.mul (.mul x y) z) (.mul x (.mul y z))
  | phaseFlatten (n m x) : Step (.scale n (.scale m x)) (.scale ((n+m)%4) x)
  | phasePullLeft (n x y) : Step (.mul (.scale n x) y) (.scale n (.mul x y))
  | phasePullRight (n x y) : Step (.mul x (.scale n y)) (.scale n (.mul x y))
  | adjAtom (a : B) : Step (.adj (.atom a)) (.atom (star a))
  | adjAdj (x) : Step (.adj (.adj x)) x
  | adjWord (x y) : Step (.adj (.mul x y)) (.mul (.adj y) (.adj x))
  | adjScale (n x) : Step (.adj (.scale n x)) (.scale ((3*n)%4) (.adj x))
  | adjBracket (anti x y) : Step (.adj (.bracket anti x y)) (.bracket anti (.adj y) (.adj x))
  | commSelf (x) : Step (.bracket false x x) (.atom 0)
  | commAtom (anti) (a b : B) : (if anti then a*b = -(b*a) else Commute a b) →
      Step (.bracket anti (.atom a) (.atom b)) (.atom 0)
  | bracketSwap (anti x y) : Step (.bracket anti x y)
      (if anti then .bracket true y x else .scale 2 (.bracket false y x))
  | bracketPhaseLeft (anti n x y) : Step (.bracket anti (.scale n x) y) (.scale n (.bracket anti x y))
  | bracketPhaseRight (anti n x y) : Step (.bracket anti x (.scale n y)) (.scale n (.bracket anti x y))
  | zeroLeft (x) : Step (.mul (.atom 0) x) (.atom 0)
  | zeroRight (x) : Step (.mul x (.atom 0)) (.atom 0)
  | bracketZeroLeft (anti x) : Step (.bracket anti (.atom 0) x) (.atom 0)
  | bracketZeroRight (anti x) : Step (.bracket anti x (.atom 0)) (.atom 0)
  | scaleZero (n) : Step (.scale n (.atom 0)) (.atom 0)
  | scaleCtx {x y} (n) : Step x y → Step (.scale n x) (.scale n y)
  | adjCtx {x y} : Step x y → Step (.adj x) (.adj y)
  | mulCtx {x y u v} : Step x y → Step u v → Step (.mul x u) (.mul y v)
  | bracketCtx {x y u v} (anti) : Step x y → Step u v → Step (.bracket anti x u) (.bracket anti y v)
  | refl (x) : Step x x

noncomputable def factor (axis : PauliAxis) : WordExpr (Matrix (Fin 2) (Fin 2) ℂ) X :=
  .atom (PauliMatrix.pauliMatrix (.inr axis))

theorem pauli_step (a b : PauliAxis) :
    Step (.mul (factor (X := X) a) (factor b))
      (if a = b then .atom 1 else .scale (if b = a + 1 then 1 else 3) (factor (-(a+b)))) := by
  have eq := pauli_mul a b
  by_cases same : a = b
  · subst b
    simpa only [if_true, factor, PauliMatrix.pauliMatrix_mul_self] using
      (Step.mulAtom (X := X) (PauliMatrix.pauliMatrix (.inr a)) (PauliMatrix.pauliMatrix (.inr a)))
  · simp only [if_neg same, factor]
    apply Step.mulPhased
    rw [eq, if_neg same]
    by_cases cyclic : b = a+1 <;> simp [cyclic, pow_succ, Complex.I_sq]

theorem Step.sound {x y : WordExpr B X} (d : Step x y) (η : X → B) :
    x.eval η = y.eval η ∧ y.inputs ⊆ x.inputs := by
  induction d with
  | mulPhased a b c n h => exact ⟨h, by simp [inputs]⟩
  | swap a b h => exact ⟨h.eq, by simp [inputs]⟩
  | flatten x y z => simp [eval, inputs, mul_assoc, Set.union_assoc]
  | phaseFlatten n m x => exact ⟨phase_flatten n m _, Set.Subset.rfl⟩
  | adjScale n x =>
    have cube : Complex.I ^ 3 = -Complex.I := by rw [pow_succ, Complex.I_sq, neg_one_mul]
    simp [eval, inputs, ← Complex.I_pow_eq_pow_mod, pow_mul, cube]
  | bracketSwap anti x y =>
    cases anti <;> simp [eval, inputs, Complex.I_sq, PauliRewrite.bracket, add_comm, Set.union_comm]
  | bracketPhaseLeft anti n x y => exact ⟨(bracket_phase anti _ _ _).1, Set.Subset.rfl⟩
  | bracketPhaseRight anti n x y => exact ⟨(bracket_phase anti _ _ _).2, Set.Subset.rfl⟩
  | commAtom anti a b h =>
    cases anti
    · exact ⟨sub_eq_zero.mpr h.eq, by simp [inputs]⟩
    · exact ⟨by simpa [eval, PauliRewrite.bracket] using add_eq_zero_iff_eq_neg.mpr h, by simp [inputs]⟩
  | bracketZeroLeft anti x | bracketZeroRight anti x => cases anti <;> simp [inputs, eval, PauliRewrite.bracket]
  | adjBracket anti x y => exact ⟨adj_bracket anti _ _, by simp [inputs, Set.union_comm]⟩
  | scaleCtx n _ ih => exact ⟨congrArg (fun a : B => Complex.I ^ n • a) ih.1, ih.2⟩
  | adjCtx _ ih => exact ⟨congrArg star ih.1, ih.2⟩
  | mulCtx _ _ ih ik => exact ⟨congrArg₂ (· * ·) ih.1 ik.1, Set.union_subset_union ih.2 ik.2⟩
  | bracketCtx anti _ _ ih ik => exact ⟨congrArg₂ (PauliRewrite.bracket anti) ih.1 ik.1,
      Set.union_subset_union ih.2 ik.2⟩
  | adjWord x y => simp [eval, inputs, Set.union_comm]
  | mulAtom | adjAtom | adjAdj | commSelf | zeroLeft | zeroRight | scaleZero | refl | phaseOne | unitLeft | unitRight |
    phasePullLeft | phasePullRight =>
    simp [eval, inputs, PauliRewrite.bracket, Algebra.mul_smul_comm, Algebra.smul_mul_assoc]

variable {input : EpiSrc → Type w} {Γ : List (Type w)}

noncomputable def toCore (leaf : X → Core.Term input Γ B) : WordExpr B X → Core.Term input Γ B
  | .atom a => .const a
  | .var x => leaf x
  | .scale n x => .app (.const (fun a : B => Complex.I ^ n • a)) (x.toCore leaf)
  | .adj x => .app (.const star) (x.toCore leaf)
  | .mul x y => .binary (· * ·) (x.toCore leaf) (y.toCore leaf)
  | .bracket anti x y => .binary (PauliRewrite.bracket anti) (x.toCore leaf) (y.toCore leaf)

theorem toCore_eval (leaf : X → Core.Term input Γ B) (e : WordExpr B X)
    (oracle : (s : EpiSrc) → input s) (env : Core.Env Γ) :
    (e.toCore leaf).eval oracle env = e.eval (fun v => (leaf v).eval oracle env) := by
  induction e with
  | atom | var => rfl
  | scale n _ ih => exact congrArg (fun a : B => Complex.I ^ n • a) ih
  | adj _ ih => exact congrArg star ih
  | mul _ _ ia ib => exact congrArg₂ (· * ·) ia ib
  | bracket anti _ _ ia ib => exact congrArg₂ (PauliRewrite.bracket anti) ia ib

theorem toCore_sources (leaf : X → Core.Term input Γ B) (e : WordExpr B X) (s : Finset EpiSrc) :
    Core.Sources (e.toCore leaf) s ↔ ∀ x ∈ e.inputs, Core.Sources (leaf x) s := by
  have spec (t : Core.Term input Γ B) : Core.Sources t s ↔ t.reads ⊆ ↑s :=
    ⟨Core.Sources.reads, Core.sources_of_reads t s⟩
  simp only [spec]
  induction e with
  | atom => simp [inputs, toCore, Core.Term.reads]
  | var => simp [inputs, toCore]
  | scale _ a ih | adj a ih =>
    change (∅ : Set EpiSrc) ∪ (a.toCore leaf).reads ⊆ ↑s ↔ ∀ x ∈ a.inputs, (leaf x).reads ⊆ ↑s
    rw [Set.empty_union]
    exact ih
  | mul a b ia ib | bracket _ a b ia ib =>
    change (∅ ∪ (a.toCore leaf).reads) ∪ (b.toCore leaf).reads ⊆ _ ↔ _
    simp only [Set.empty_union, Set.union_subset_iff, ia, ib, inputs, Set.mem_union]
    grind

theorem core_subject_reduction {x y : WordExpr B X} (steps : Relation.ReflTransGen Step x y)
    (leaf : X → Core.Term input Γ B) {s} (d : Core.Sources (x.toCore leaf) s) :
    Core.Sources (y.toCore leaf) s := by
  induction steps with
  | refl => exact d
  | tail _ step ih =>
    apply (toCore_sources leaf _ s).2
    exact fun v hv => (toCore_sources leaf _ s).1 ih v ((step.sound (fun _ => 0)).2 hv)

structure Checks (η approx : X → B) (index : B → Prop) (remainder : Set B) (sources : Set X)
    (e : WordExpr B X) : Prop where
  type_correct : index (e.eval η)
  truncation : e.eval η - e.eval approx ∈ remainder
  source_bound : e.inputs ⊆ sources

theorem preservation {x y : WordExpr B X} (steps : Relation.ReflTransGen Step x y)
    {η approx : X → B} {index remainder sources} (typed : Checks η approx index remainder sources x) :
    Checks η approx index remainder sources y := by
  induction steps with
  | refl => exact typed
  | tail _ step ih =>
    obtain ⟨v, deps⟩ := step.sound η
    exact ⟨v ▸ ih.type_correct, by rw [← v, ← (step.sound approx).1]; exact ih.truncation,
      deps.trans ih.source_bound⟩

section SourceTyping

variable {R Site : Type*} [CommRing R] [StarRing R] [Algebra R A]
variable (lit : B → OpExpr G) (leaf : X → OpExpr G)
    (ctx : OperatorContext G Site R A)

noncomputable def toOperator : WordExpr B X → OpExpr G
  | .atom a => lit a
  | .var x => leaf x
  | .scale n x => .mul (lit (Complex.I ^ n • (1:B))) (toOperator x)
  | .adj x => .adj (toOperator x)
  | .mul x y => .mul (toOperator x) (toOperator y)
  | .bracket anti x y =>
    let a := toOperator x
    let b := toOperator y
    .add (.mul a b) (.mul (lit (if anti then 1 else -1)) (.mul b a))

theorem toOperator_interpret (value : G → B) (constants : ∀ a, (lit a).interpret value = a)
    (e : WordExpr B X) :
    (e.toOperator lit leaf).interpret value = e.eval (fun x => (leaf x).interpret value) := by
  induction e with
  | var => rfl
  | atom a => exact constants a
  | scale _ _ ih => simp [toOperator, OpExpr.interpret, constants, ih, eval, Algebra.smul_mul_assoc]
  | mul _ _ ia ib => exact congrArg₂ (· * ·) ia ib
  | adj _ ih => exact congrArg star ih
  | bracket anti _ _ ia ib =>
    cases anti <;> simp [toOperator, OpExpr.interpret, constants, ia, ib, eval, PauliRewrite.bracket, sub_eq_add_neg]

inductive Checked : WordExpr B X → WordExpr B X → Prop where
  | relation {x y} : Step x y →
      IndexCheck ctx (x.toOperator lit leaf) (y.toOperator lit leaf) → Checked x y
  | refl (x) : Checked x x
  | adj {x y} : Checked x y → Checked (.adj x) (.adj y)
  | scale {x y} (n) : Checked x y →
      KeepsExchange ctx.sign (lit (Complex.I ^ n • (1:B))) (x.toOperator lit leaf)
        (lit (Complex.I ^ n • (1:B))) (y.toOperator lit leaf) →
      Checked (.scale n x) (.scale n y)
  | mul {x y u v} : Checked x y → Checked u v →
      KeepsExchange ctx.sign (x.toOperator lit leaf) (u.toOperator lit leaf)
        (y.toOperator lit leaf) (v.toOperator lit leaf) →
      Checked (.mul x u) (.mul y v)
  | bracket {x y u v} (anti : Bool) : Checked x y → Checked u v →
      KeepsExchange ctx.sign (x.toOperator lit leaf) (u.toOperator lit leaf)
        (y.toOperator lit leaf) (v.toOperator lit leaf) →
      KeepsExchange ctx.sign (u.toOperator lit leaf) (x.toOperator lit leaf)
        (v.toOperator lit leaf) (y.toOperator lit leaf) →
      KeepsExchange ctx.sign (lit (if anti then 1 else -1)) (.mul (u.toOperator lit leaf) (x.toOperator lit leaf))
        (lit (if anti then 1 else -1)) (.mul (v.toOperator lit leaf) (y.toOperator lit leaf)) →
      Checked (.bracket anti x u) (.bracket anti y v)

variable {lit leaf ctx}

theorem Checked.adjAdj (x : WordExpr B X) :
    Checked lit leaf ctx (.adj (.adj x)) x :=
  .relation (.adjAdj x) (.adjAdj _)

theorem Checked.flatten (x y z : WordExpr B X)
    (split : ∀ t, Exchange ctx.sign (.mul (x.toOperator lit leaf) (y.toOperator lit leaf))
      (z.toOperator lit leaf) t →
      ∃ s u, Exchange ctx.sign (x.toOperator lit leaf) (z.toOperator lit leaf) s ∧
        Exchange ctx.sign (y.toOperator lit leaf) (z.toOperator lit leaf) u ∧ t = s * u) :
    Checked lit leaf ctx (.mul (.mul x y) z) (.mul x (.mul y z)) :=
  .relation (.flatten x y z) (.flatten split)

theorem Checked.swap (a b : B) (comm : Commute a b)
    (graded : Commute ((lit a).sectorIndex ctx.grade) ((lit b).sectorIndex ctx.grade))
    (charged : Commute ((lit a).sectorIndex ctx.charge) ((lit b).sectorIndex ctx.charge))
    (represented : Commute ((lit a).sectorIndex ctx.rep) ((lit b).sectorIndex ctx.rep))
    (signs : KeepsExchange ctx.sign (lit a) (lit b) (lit b) (lit a)) :
    Checked lit leaf ctx (.mul (.atom a) (.atom b)) (.mul (.atom b) (.atom a)) :=
  .relation (.swap a b comm) (.swap graded charged represented signs)

theorem Checked.infer {x y : WordExpr B X} (step : Checked lit leaf ctx x y) :
    Step x y ∧ IndexCheck ctx (x.toOperator lit leaf) (y.toOperator lit leaf) := by
  induction step with
  | relation rule indices => exact ⟨rule,indices⟩
  | refl => exact ⟨.refl _,.refl _⟩
  | adj _ ih => exact ⟨.adjCtx ih.1,ih.2.adj⟩
  | scale n _ sign ih => exact ⟨.scaleCtx n ih.1,(IndexCheck.refl _).mul ih.2 sign⟩
  | mul _ _ sign ia ib => exact ⟨.mulCtx ia.1 ib.1,ia.2.mul ib.2 sign⟩
  | bracket anti _ _ xy yx phase ia ib =>
    exact ⟨.bracketCtx anti ia.1 ib.1,
      (ia.2.mul ib.2 xy).add ((IndexCheck.refl _).mul (ib.2.mul ia.2 yx) phase)⟩

theorem subject_reduction {x y : WordExpr B X} {U V W h region S I}
    (steps : Relation.ReflTransGen (Checked lit leaf ctx) x y)
    (typed : JointTyping ctx.sign ctx.site ctx.grade ctx.charge ctx.rep ctx.support ctx.error
      (x.toOperator lit leaf) U V W h region S I) :
    JointTyping ctx.sign ctx.site ctx.grade ctx.charge ctx.rep ctx.support ctx.error
      (y.toOperator lit leaf) U V W h region S I ∧ y.inputs ⊆ x.inputs ∧ ∀ η, x.eval η = y.eval η := by
  induction steps with
  | refl => exact ⟨typed,Set.Subset.rfl,fun _ => rfl⟩
  | tail _ step ih =>
    obtain ⟨rule,check⟩ := step.infer
    exact ⟨check.reconstruct ih.1, (rule.sound (fun _ => 0)).2.trans ih.2.1,
      fun η => (ih.2.2 η).trans (rule.sound η).1⟩

end SourceTyping

end WordExpr

end PauliRewrite

namespace TermStream

variable {K R : Type*} [DecidableEq K] [CommRing R]

noncomputable def normalForm (terms : List (K × R)) : K →₀ R :=
  (terms.map fun t => Finsupp.single t.1 t.2).sum

inductive Step : List (K × R) → List (K × R) → Prop where
  | merge (k : K) (a b : R) : Step [(k,a),(k,b)] [(k,a+b)]
  | dropZero (k : K) : Step [(k,(0 : R))] []
  | reorder {l r : List (K × R)} : l.Perm r → Step l r
  | coeff {a b : R} (k : K) : a = b → Step [(k,a)] [(k,b)]
  | append {l r : List (K × R)} (before after : List (K × R)) : Step l r →
      Step (before ++ l ++ after) (before ++ r ++ after)

theorem Step.normal {l r : List (K × R)} (d : Step l r) : normalForm l = normalForm r := by
  induction d with
  | merge k a b => simp [normalForm, Finsupp.single_add]
  | dropZero k => simp [normalForm]
  | reorder h => exact (h.map _).sum_eq
  | coeff k h => rw [h]
  | append before after _ ih =>
    simpa [normalForm, List.map_append] using congrArg (fun x => normalForm before + x + normalForm after) ih

structure Checks (keyType : K → Prop) (exactCoeff : K → R) (I : Ideal R)
    (terms : List (K × R)) : Prop where
  types : ∀ k ∈ (normalForm terms).support, keyType k
  error : ∀ k, exactCoeff k - normalForm terms k ∈ I

theorem preservation {keyType : K → Prop} {exactCoeff : K → R} {I : Ideal R}
    {before after : List (K × R)} (steps : Relation.ReflTransGen Step before after)
    (typed : Checks keyType exactCoeff I before) : Checks keyType exactCoeff I after := by
  have h : normalForm before = normalForm after := by
    induction steps with
    | refl => rfl
    | tail _ d ih => exact ih.trans d.normal
  exact ⟨by simpa only [← h] using typed.types, by simpa only [← h] using typed.error⟩

end TermStream

section Majorana

variable {V : Type*} [AddCommGroup V] [Module ℝ V] (Q : QuadraticForm ℝ V)
    {Mode : Type*} [DecidableEq Mode] (v : Mode → V)
    (unitNorm : ∀ i, Q (v i) = 1) (orthogonal : Pairwise fun i j => Q.IsOrtho (v i) (v j))

local instance : StarRing (CliffordAlgebra Q) where
  star := CliffordAlgebra.reverse
  star_involutive := CliffordAlgebra.reverse_reverse
  star_mul := CliffordAlgebra.reverse.map_mul
  star_add := map_add _

include unitNorm orthogonal in
def majoranaModel : OperatorModel Mode (CliffordAlgebra Q) majoranaExchange where
  op i := CliffordAlgebra.ι Q (v i)
  adjoint i := CliffordAlgebra.reverse_ι _
  square i := by rw [CliffordAlgebra.ι_sq_scalar, unitNorm, map_one]
  exchange i j := by
    by_cases h : i = j
    · simp [majoranaExchange, h]
    · simpa [majoranaExchange, h] using
        CliffordAlgebra.ι_mul_ι_comm_of_isOrtho (orthogonal (Ne.symm h))

end Majorana

end WeylLib.Metatheory

namespace WeylLib.Physics
open CondensedMatter CondensedMatter.Crystal

section
variable {G F : Type*} [AddCommGroup G] [Finite F] [DecidableEq G] [DecidableEq F]
  (bonds : List (Bond G F))

theorem bond_semantics (x y : CellSite G F) :
    (PeriodicGraph.ofBonds bonds).toSimpleGraph.Adj x y ↔
      x ≠ y ∧ ∃ b ∈ bonds,
        (x.label = b.source ∧ y.label = b.target ∧ y.cell = x.cell + b.displacement) ∨
        (y.label = b.source ∧ x.label = b.target ∧ x.cell = y.cell + b.displacement) := Iff.rfl

section
variable [AddGroup.FG G] [Nonempty F]

def crystalSites (G F : Type*) [AddCommGroup G] [AddGroup.FG G] [Finite F] [Nonempty F] :
    CellSite G F ≃ (Physlib.CondensedMatter.Crystal.ofUnitCell G F).Site where
  toFun x := ⟨x.cell,x.label⟩
  invFun x := ⟨x.cell,x.label⟩
  left_inv _ := rfl
  right_inv _ := rfl

def crystalGraph : Physlib.CondensedMatter.Crystal.PeriodicGraph
    (Physlib.CondensedMatter.Crystal.ofUnitCell G F) :=
  Physlib.CondensedMatter.Crystal.PeriodicGraph.ofBonds
    (bonds.map fun b => ⟨b.source,b.target,b.displacement⟩).toFinset

theorem crystal_adj (x y : CellSite G F) :
    (crystalGraph bonds).toSimpleGraph.Adj (crystalSites G F x) (crystalSites G F y) ↔
    (PeriodicGraph.ofBonds bonds).toSimpleGraph.Adj x y := by
  simp only [crystalGraph,Physlib.CondensedMatter.Crystal.PeriodicGraph.ofBonds]
  rw [Physlib.CondensedMatter.Crystal.PeriodicGraph.adj_graphOfBonds,bond_semantics]
  simp only [ne_eq,Equiv.apply_eq_iff_eq,List.mem_toFinset,List.mem_map,exists_exists_and_eq_and]
  rfl

omit [DecidableEq G] [DecidableEq F] in
def crystalSymmetry (s : CellSymmetry G F) : Physlib.CondensedMatter.Crystal.Symmetry
    (Physlib.CondensedMatter.Crystal.ofUnitCell G F) where
  toEquiv := (crystalSites G F).symm.trans ((MulAction.toPerm s).trans (crystalSites G F))
  latticeAut := s.linear
  map_vadd' := by
    intro a x
    change (crystalSites G F) (s • (⟨a + x.cell,x.label⟩ : CellSite G F)) =
      s.linear a +ᵥ (crystalSites G F) (s • (⟨x.cell,x.label⟩ : CellSite G F))
    simp [CellSymmetry.smul_def,crystalSites,Physlib.CondensedMatter.Crystal.Site.vadd_def,
      add_assoc]

end

variable [TopologicalSpace G] [DiscreteTopology G]

theorem momentum_sector (χ : BrillouinZone G) (s : (PeriodicGraph.ofBonds bonds).symmetries) :
    (QuotientGroup.mk s : (PeriodicGraph.ofBonds bonds).pointGroup) ∈
      (PeriodicGraph.ofBonds bonds).littleCoGroup χ ↔
      ∀ a : G, χ (Multiplicative.ofAdd (s.val.linear.symm a)) = χ (Multiplicative.ofAdd a) := by
  change s ∈ (PeriodicGraph.ofBonds bonds).littleGroup χ ↔ _
  rw [PeriodicGraph.mem_littleGroup]
  exact ⟨fun h a => congrArg (fun k : BrillouinZone G => k (Multiplicative.ofAdd a)) h,
    fun h => by ext1 a; exact h a.toAdd⟩

end

open PhyslibAlpha.Sl2 StandardSl2Module

theorem spin_response {k m : ℕ} (hkm : 0 < k + m) {j : Fin (min k m + 1)}
    {T : StandardSl2Module ℝ k →ₗ[ℝ] StandardSl2Module ℝ m →ₗ[ℝ]
      StandardSl2Module ℝ (k + m - 2 * (j : ℕ))} (hT : IsTensorOperator T) :
    ∃ R : ℝ, (∀ q r s : ℕ, invForm ℝ _ (normVec _ s) (T (normVec k q) (normVec m r)) =
      R * cgCoefficient k m j s q r) ∧ ∀ r : ℕ, r ≤ m →
      ∑ q ∈ Finset.range (k + 1), ∑ s ∈ Finset.range (k + m - 2 * (j : ℕ) + 1),
        (invForm ℝ _ (normVec _ s) (T (normVec k q) (normVec m r))) ^ 2 =
          R ^ 2 * (((k + m - 2 * (j : ℕ) + 1 : ℕ) : ℝ) / ((m + 1 : ℕ) : ℝ)) := by
  obtain ⟨R,h⟩ := hT.exists_normVec_eq hkm
  exact ⟨R,h,fun _ hr => IsTensorOperator.sum_sq_normVec hkm R h hr⟩

theorem recoupling_weight {a b c : ℕ} (hab : 0 < a + b) (hbc : 0 < b + c) (ha : 0 < a)
    {K l : ℕ} {i : Fin (min a b + 1)} {j : Fin (min b c + 1)}
    (hA : ValidA a b c K i) (hB : ValidB a b c K j) (hl : l ≤ a + b + c - 2 * K) :
    recoupling hab hbc K l i j ^ 2 =
      (((a + b - 2 * (i : ℕ) + 1 : ℕ) : ℝ) * ((b + c - 2 * (j : ℕ) + 1 : ℕ) : ℝ)) *
        sixJ hab hbc K i j ^ 2 := by
  rw [recoupling_eq_sixJ hab hbc ha hA hB hl,mul_pow,mul_pow,← pow_mul,
    Nat.mul_comm _ 2,pow_mul,neg_sq,one_pow,one_pow,one_mul,Real.sq_sqrt (by positivity)]

end WeylLib.Physics
