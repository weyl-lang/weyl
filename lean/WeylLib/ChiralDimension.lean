import WeylLib.ChiralPair
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same

def Entry.generator (p : Polynomial) : Entry p :=
  match h : p.higher with
  | [] => ⟨[-p.constant],by simp [Polynomial.coeffs,h],1,by decide⟩
  | _ :: xs => ⟨0 :: 1 :: List.replicate xs.length 0,by simp [Polynomial.coeffs,h],1,by decide⟩

def Entry.power {p : Polynomial} (a : Entry p) : ℕ → Entry p
  | 0 => 1
  | k+1 => power a k * a

variable {p : Polynomial} {z : ℂ}

/-- In degree one the residue of X is the negative constant term. -/
theorem generator_eval (root : Scalar.eval z p.lower + z ^ p.lower.length = 0) :
    eval z (generator p) = z := by
  unfold generator
  split
  · rename_i h
    have e : (p.constant : ℂ) + z = 0 := by
      simpa [Polynomial.lower,Polynomial.coeffs,h,rational,Scalar.eval] using root
    simp [eval,rational,Scalar.eval,← neg_eq_of_add_eq_zero_left e]
  · simp [eval,rational,Scalar.eval,Scalar.zero]

theorem power_eval (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (v : Entry p) (k : ℕ) : eval z (power v k) = eval z v ^ k := by
  induction k with
  | zero => simp [power]
  | succ k ih => rw [power,eval_mul root,ih,pow_succ]

/-- Recover positivity from an explicit angle in the first quadrant. -/
theorem angle {n k : ℕ} (hk : 4*k < n)
    (hz : z = Complex.exp (2 * Real.pi * Complex.I / n))
    (x : ℂ) (eqn : x * z ^ k = 1 + z ^ (2*k)) : 0 < x.re ∧ (x.re : ℂ) = x := by
  let θ := (k : ℝ)*2*Real.pi/n
  have hn : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hθ : θ ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
    constructor
    · have hθ : 0 ≤ θ := by unfold θ; positivity
      linarith [Real.pi_pos]
    · apply (div_lt_iff₀ hn).mpr
      have h : 4 * (k : ℝ) < n := by exact_mod_cast hk
      linarith [mul_lt_mul_of_pos_right h Real.pi_pos]
  have zk : z^k = Complex.exp (θ * Complex.I) := by
    rw [hz,← Complex.exp_nat_mul]
    congr 1
    unfold θ
    push_cast
    ring
  have nz : z ^ k ≠ 0 := zk.symm ▸ Complex.exp_ne_zero _
  have eq : x = z^k + (z^k)⁻¹ := by
    apply mul_right_cancel₀ nz
    rw [eqn,add_mul,inv_mul_cancel₀ nz, two_mul,pow_add, add_comm]
  have re : x = ↑(2 * Real.cos θ) := by
    rw [eq,zk,← Complex.exp_neg,Complex.ofReal_mul,Complex.ofReal_ofNat,
      Complex.ofReal_cos,Complex.cos]
    ring
  rw [re,Complex.ofReal_re]
  exact ⟨mul_pos (by norm_num) (Real.cos_pos_of_mem_Ioo hθ),rfl⟩

structure Symbols.Positive {L : Type} [Zero L] [Fintype L] (D : Symbols L) : Prop where
  real : ∀ i, 0 < (D.dim i).re ∧ ((D.dim i).re : ℂ) = D.dim i
  unit : D.dim 0 = 1
  mul : ∀ a b, D.dim a * D.dim b = ∑ c, if D.N a b c then D.dim c else 0

namespace Input
variable {r : ℕ} [NeZero r] (C : Input p r)

abbrev DimensionCheck (n : ℕ) :=
  C.dim 0 = 1 ∧
  (∀ i, C.dim i = 1 ∨
    (∃ k : Fin n, 4*k.val < n ∧
      C.dim i * power (generator p) k.val ≐ 1 + power (generator p) (2*k.val)) ∨
    (∃ k₁ k₂ : Fin n, 4*k₁.val < n ∧ 4*k₂.val < n ∧
      C.dim i * power (generator p) (k₁.val + k₂.val) ≐
        (1 + power (generator p) (2*k₁.val)) * (1 + power (generator p) (2*k₂.val)))) ∧
  (∀ a b, C.dim a * C.dim b ≐ total fun c => if C.N a b c then C.dim c else 0)

theorem positive {n : ℕ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (hz : z = Complex.exp (2 * Real.pi * Complex.I / n))
    (hc : C.DimensionCheck n) : (C.symbols z).Positive := by
  constructor
  · intro i
    rcases hc.2.1 i with h|⟨k,hk,h⟩|⟨k₁,k₂,hk₁,hk₂,h⟩
    · simp [symbols,h]
    · apply angle hk hz
      simpa only [symbols,eval_add,eval_mul root,power_eval root, generator_eval root,
        eval_one] using eval_same (z := z) h
    · have hne : z ≠ 0 := hz ▸ Complex.exp_ne_zero _
      have ha := angle hk₁ hz ((1 + z ^ (2 * k₁.val)) * (z ^ k₁.val)⁻¹)
        (by rw [mul_assoc,inv_mul_cancel₀ (pow_ne_zero _ hne),mul_one])
      have hb := angle hk₂ hz ((1 + z ^ (2 * k₂.val)) * (z ^ k₂.val)⁻¹)
        (by rw [mul_assoc,inv_mul_cancel₀ (pow_ne_zero _ hne),mul_one])
      have hev := eval_same (z := z) h
      simp only [eval_add,eval_mul root,power_eval root,generator_eval root,eval_one] at hev
      have hx : (C.symbols z).dim i =
          ((1 + z ^ (2 * k₁.val)) * (z ^ k₁.val)⁻¹) *
          ((1 + z ^ (2 * k₂.val)) * (z ^ k₂.val)⁻¹) := by
        apply mul_right_cancel₀ (pow_ne_zero (k₁.val + k₂.val) hne)
        change eval z (C.dim i) * z ^ (k₁.val + k₂.val) = _
        rw [hev,pow_add]
        field_simp [pow_ne_zero _ hne]
      rw [hx,← ha.2,← hb.2,← Complex.ofReal_mul,Complex.ofReal_re]
      exact ⟨mul_pos ha.1 hb.1,rfl⟩
  · simp [symbols,hc.1]
  · intro a b
    simpa only [symbols,eval_mul root,eval_total,eval_ite,eval_zero] using!
      eval_same (z := z) (hc.2.2 a b)
end Input

namespace Symbols
variable {L : Type} [Fintype L] [Zero L] {D : Symbols L}

theorem Positive.paired (h : D.Positive) (B : Crossing L ℂ) : (D.paired B).Positive := by
  constructor
  · intro x
    have he : (D.paired B).dim x = ↑((D.dim x.1).re * (D.dim x.2).re) := by
      rw [Complex.ofReal_mul,(h.real _).2,(h.real _).2]; rfl
    rw [he,Complex.ofReal_re]
    exact ⟨mul_pos (h.real _).1 (h.real _).1,rfl⟩
  · change D.dim 0 * D.dim 0 = 1
    rw [h.unit,one_mul]
  · intro a b
    change D.dim a.1 * D.dim a.2 * (D.dim b.1 * D.dim b.2) = _
    rw [mul_mul_mul_comm,h.mul,h.mul,Fintype.sum_prod_type,Finset.sum_mul]
    simp only [Finset.mul_sum,Symbols.paired,size,Bool.and_eq_true]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    split_ifs <;> simp_all

end Symbols
end WeylLib.Chiral
