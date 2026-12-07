/-
Core metatheory of `λ_Weyl` (DESIGN.md Appendix C.7):
1. Theorem 5 (`Exact` Non-interference): expressions whose static epistemic grade is
   empty cannot depend on epistemic inputs (e.g. Padé extrapolation or neural oracles),
   including across division (`Div`).
2. Strict-index parity soundness with `Parity.mixed`: scaling by a general complex
   scalar breaks `𝒯`-parity to `mixed`, which is rejected by time-reversal invariance
   and cannot be laundered through `none` in strict addition.
3. Pauli bicharacter `T-Mul` Hermiticity soundness (`herm_product`).

Zero `sorry`, zero `native_decide`, zero external axioms beyond Lean's standard kernel.
-/

namespace WeylLib.Metatheory

/-! ### 1. Theorem 5: `Exact` Non-Interference for Graded Expressions -/

/-- Epistemic source identifier. -/
abbrev EpiSrc := Nat

/-- Core expression fragment with exact constants, epistemic inputs, arithmetic, and `Est`. -/
inductive CoreExpr where
  | exactConst (v : Int)
  | epiInput (src : EpiSrc)
  | add (a b : CoreExpr)
  | mul (a b : CoreExpr)
  | div (a b : CoreExpr)
  | est (src : EpiSrc) (e : CoreExpr)
  deriving DecidableEq, Repr

/-- Static epistemic source set synthesized by `λ_Weyl` (`⊕`, `⊛`, `Div`, `Est`). -/
def epiOf : CoreExpr → List EpiSrc
  | .exactConst _ => []
  | .epiInput s => [s]
  | .add a b => epiOf a ++ epiOf b
  | .mul a b => epiOf a ++ epiOf b
  | .div a b => epiOf a ++ epiOf b
  | .est s e => s :: epiOf e

/-- Operational semantics parameterized by an epistemic oracle `oracle : EpiSrc → Int`. -/
def eval (oracle : EpiSrc → Int) : CoreExpr → Int
  | .exactConst v => v
  | .epiInput s => oracle s
  | .add a b => eval oracle a + eval oracle b
  | .mul a b => eval oracle a * eval oracle b
  | .div a b => eval oracle a / eval oracle b
  | .est s _ => oracle s

/-- Theorem 5 (`Exact` Non-Interference):
    If an expression has empty static epistemic grade (`epiOf e = []`), its denotation
    is identical under any two epistemic oracles `o₁` and `o₂`. -/
theorem exact_noninterference (e : CoreExpr) (o₁ o₂ : EpiSrc → Int)
    (h : epiOf e = []) : eval o₁ e = eval o₂ e := by
  induction e with
  | exactConst v => rfl
  | epiInput s => simp [epiOf] at h
  | add a b iha ihb =>
    simp [epiOf] at h
    simp [eval, iha h.1, ihb h.2]
  | mul a b iha ihb =>
    simp [epiOf] at h
    simp [eval, iha h.1, ihb h.2]
  | div a b iha ihb =>
    simp [epiOf] at h
    simp [eval, iha h.1, ihb h.2]
  | est s e _ => simp [epiOf] at h

/-! ### 2. Strict-Index Parity Soundness (`Parity.mixed`) -/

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

/-! ### 3. Pauli Bicharacter `T-Mul` Hermiticity Soundness -/

inductive Herm where
  | herm
  | antiHerm
  | gen
  deriving DecidableEq, Repr

inductive Sign where
  | pos
  | neg
  deriving DecidableEq, Repr

def Sign.mul : Sign → Sign → Sign
  | .pos, s => s
  | .neg, .pos => .neg
  | .neg, .neg => .pos

def hermSign : Herm → Option Sign
  | .herm => some .pos
  | .antiHerm => some .neg
  | .gen => none

/-- `herm_product` in `crates/weyl-types/src/rules.rs`. -/
def hermProduct (h₁ h₂ : Herm) (eps : Sign) : Herm :=
  match h₁, h₂, eps with
  | .herm, .herm, .pos => .herm
  | .herm, .herm, .neg => .antiHerm
  | .antiHerm, .antiHerm, .pos => .herm
  | .antiHerm, .antiHerm, .neg => .antiHerm
  | .herm, .antiHerm, .pos => .antiHerm
  | .herm, .antiHerm, .neg => .herm
  | .antiHerm, .herm, .pos => .antiHerm
  | .antiHerm, .herm, .neg => .herm
  | _, _, _ => .gen

/-- Soundness of `T-Mul` Hermiticity: if `A† = s₁ A`, `B† = s₂ B`, and `AB = ε BA`,
    then `(AB)† = B† A† = s₂ s₁ B A = (s₁ s₂ ε) (AB)`, which matches `hermProduct`. -/
theorem herm_mul_sound (h₁ h₂ : Herm) (eps : Sign) (s₁ s₂ : Sign)
    (hs₁ : hermSign h₁ = some s₁) (hs₂ : hermSign h₂ = some s₂) :
    hermSign (hermProduct h₁ h₂ eps) = some (s₁.mul (s₂.mul eps)) := by
  cases h₁ <;> cases h₂ <;> cases eps <;> cases s₁ <;> cases s₂ <;> simp_all [hermSign, hermProduct, Sign.mul]

end WeylLib.Metatheory
