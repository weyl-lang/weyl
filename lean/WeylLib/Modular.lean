/-
Milestone L1: the modular relations of the ribbon labels.

`S⁴ = 1` holds on every label. `(ST)³ = S²` holds on a label `(g, h)` exactly under the
hypothesis `g h = h g`, which the statements carry explicitly.
-/
import WeylLib.RibbonDefs
import Mathlib.Tactic.Group

namespace WeylLib

variable {G : Type*} [Group G]

/-- `S⁴ = 1` on labels. -/
theorem labelS_pow_four (p : G × G) : labelS (labelS (labelS (labelS p))) = p := by
  rcases p with ⟨g, h⟩
  simp

/-- `S²` is inversion of both labels. -/
theorem labelS_sq (g h : G) : labelS (labelS (g, h)) = (g⁻¹, h⁻¹) := by
  simp

/-- `(ST)³ = S²` on commuting labels. -/
theorem label_ST_cubed (g h : G) (comm : g * h = h * g) :
    labelS (labelT (labelS (labelT (labelS (labelT (g, h)))))) = labelS (labelS (g, h)) := by
  have h1 : g * h * g⁻¹ = h := by rw [comm, mul_inv_cancel_right]
  simp [h1, mul_inv_rev]

/-- The hypothesis is needed: `(ST)³ = S²` on `(g, h)` forces `g h = h g`. -/
theorem label_ST_cubed_iff (g h : G) :
    labelS (labelT (labelS (labelT (labelS (labelT (g, h)))))) = labelS (labelS (g, h)) ↔
      g * h = h * g := by
  constructor
  · intro e
    simp only [labelS_mk, labelT_mk, Prod.mk.injEq] at e
    have e1 := e.1
    -- e1 : (g * h * (g * h * g⁻¹)⁻¹)⁻¹ = g⁻¹
    have e2 : g * h * (g * h * g⁻¹)⁻¹ = g := by
      have := congrArg (·⁻¹) e1
      simpa using this
    have e3 : g * h = g * (g * h * g⁻¹) := by
      calc g * h = g * h * (g * h * g⁻¹)⁻¹ * (g * h * g⁻¹) := by group
        _ = g * (g * h * g⁻¹) := by rw [e2]
    have e4 : h = g * h * g⁻¹ := mul_left_cancel e3
    calc g * h = g * h * g⁻¹ * g := by group
      _ = h * g := by rw [← e4]
  · exact label_ST_cubed g h

/-! ### The same relations on elements of the algebra -/

/-- The inverse of `labelS`: `S` acts on coefficients by precomposition with it. -/
def invS (p : G × G) : G × G := (p.2⁻¹, p.1)

/-- The inverse of `labelT`. -/
def invT (p : G × G) : G × G := (p.1, p.1⁻¹ * p.2)

theorem commute_invS (p : G × G) : Commute (invS p).1 (invS p).2 ↔ Commute p.1 p.2 := by
  rcases p with ⟨g, h⟩
  simp only [invS]
  rw [Commute.inv_left_iff]
  exact ⟨Commute.symm, Commute.symm⟩

theorem commute_invT (p : G × G) : Commute (invT p).1 (invT p).2 ↔ Commute p.1 p.2 := by
  rcases p with ⟨g, h⟩
  simp only [invT]
  constructor
  · intro e
    have := (Commute.refl g).mul_right e
    simpa using this
  · intro e
    exact ((Commute.refl g).inv_right).mul_right e

namespace Ribbon

variable {k : Type*}

theorem S_apply (a : Ribbon G k) (p : G × G) : S a p = a (invS p) := rfl

theorem T_apply (a : Ribbon G k) (p : G × G) : T a p = a (invT p) := rfl

/-- `S⁴ = 1` on the whole algebra. -/
theorem S_pow_four (a : Ribbon G k) : S (S (S (S a))) = a := by
  funext p
  rcases p with ⟨g, h⟩
  simp [S]

/-- An element is supported on commuting labels. -/
def CommSupported [Zero k] (a : Ribbon G k) : Prop :=
  ∀ p : G × G, ¬ Commute p.1 p.2 → a p = 0

/-- `(ST)³ = S²` on the span of the commuting labels. -/
theorem ST_cubed [Zero k] (a : Ribbon G k) (ha : CommSupported a) :
    S (T (S (T (S (T a))))) = S (S a) := by
  funext p
  rcases p with ⟨g, h⟩
  simp only [S_apply, T_apply]
  by_cases c : Commute g h
  · have e : h * g = g * h := c.eq.symm
    have k1 : h * g * h⁻¹ = g := by rw [e, mul_inv_cancel_right]
    congr 1
    simp only [invS, invT, inv_inv, Prod.mk.injEq]
    constructor
    · rw [k1]
    · rw [k1, mul_inv_rev, mul_inv_cancel_left]
  · have n1 : ¬ Commute (invT (invS (invT (invS (invT (invS (g, h))))))).1
        (invT (invS (invT (invS (invT (invS (g, h))))))).2 := by
      rw [commute_invT, commute_invS, commute_invT, commute_invS, commute_invT, commute_invS]
      exact c
    have n2 : ¬ Commute (invS (invS (g, h))).1 (invS (invS (g, h))).2 := by
      rw [commute_invS, commute_invS]
      exact c
    rw [ha _ n1, ha _ n2]

end Ribbon

end WeylLib
