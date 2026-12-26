import WeylLib.PointedIndex
import WeylLib.PointedCenter
import WeylLib.DoubleSymbols

/-! Evaluation of the submitted cyclotomic entries as categorical traces.
The reduction polynomial is checked at the same complex root used by
the additive character. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology
open WeylLib.Topo.DoubleRep RibbonCheck
noncomputable section
variable {q : ℕ} [NeZero q] {I : Type}

def phaseValue (φ : Value) (k : ℕ) : Value :=
  mul φ (List.replicate k 0 ++ [1]) (1 :: List.replicate (φ.length - 1) 0)

def zeta (q : ℕ) : ℂ := Complex.exp (2 * Real.pi * Complex.I / q)

lemma pow_zeta (a : ZMod q) : zeta q ^ a.val = ↑(root a) := by
  have e (m : ℕ) : zeta q ^ m = (root (m : ZMod q) : ℂ) := by
    induction m with
    | zero => simp
    | succ n ih =>
      rw [pow_succ,ih,Nat.cast_succ,root_add,Units.val_mul]
      have h : (root (1:ZMod q) : ℂ) = zeta q := by
        change ZMod.stdAddChar (1:ZMod q) = _
        simpa [zeta] using ZMod.stdAddChar_coe (N := q) 1
      rw [h]
  simpa using e a.val

theorem phase_eval (φ : Value) (h : Scalar.eval (zeta q) φ + zeta q ^ φ.length = 0)
    (pos : 0 < φ.length) (a : ZMod q) :
    Scalar.eval (zeta q) (phaseValue φ a.val) = ↑(root a) := by
  unfold phaseValue
  rw [(Scalar.product _ h pos _ _ (by simp; omega)).2]
  simp [Scalar.append,Scalar.zero,Scalar.eval,pow_zeta]

/-- S is the unnormalized inverse link. Scalar coefficients are ordered
from the constant coefficient upwards. -/
structure Measured (C : Chart q I) (φ : Value) (S : I → I → Value) (T : I → Value) : Prop where
  link : ∀ i j, S i j = phaseValue φ
    (-( (C.c j).2.toAdd * (C.c i).1.toAdd + (C.c i).2.toAdd * (C.c j).1.toAdd)).val
  turn : ∀ i, T i = phaseValue φ ((C.c i).2.toAdd * (C.c i).1.toAdd).val

/-- Evaluate the reduction polynomial once per residue. Each submitted
entry is still checked, including all of its coefficients. -/
theorem measuredBy {C : Chart q I} {φ : Value} {S : I → I → Value} {T : I → Value}
    (values : ℕ → Value)
    (root_table : ∀ k : Fin q, values k.val = phaseValue φ k.val)
    (link : ∀ i j, S i j = values
      (-((C.c j).2.toAdd * (C.c i).1.toAdd + (C.c i).2.toAdd * (C.c j).1.toAdd)).val)
    (turn : ∀ i, T i = values ((C.c i).2.toAdd * (C.c i).1.toAdd).val) :
    Measured C φ S T := by
  have e (a : ZMod q) : values a.val = phaseValue φ a.val := root_table ⟨_,a.val_lt⟩
  exact ⟨fun i j => (link i j).trans (e _),fun i => (turn i).trans (e _)⟩

theorem traces {C : Chart q I} {φ : Value} {S : I → I → Value} {T : I → Value}
    (h : Scalar.eval (zeta q) φ + zeta q ^ φ.length = 0) (pos : 0 < φ.length)
    (m : Measured C φ S T) :
    (∀ i j, TwistedDouble.trace ((charge (C.c i)).obj ⊗ (charge (C.c j)).obj)
      ((β_ (charge (C.c j)).obj (charge (C.c i)).obj).inv ≫
        (β_ (charge (C.c i)).obj (charge (C.c j)).obj).inv) =
      Scalar.eval (zeta q) (S i j)) ∧
    (∀ i, TwistedDouble.rotation (charge (C.c i)).obj =
      Scalar.eval (zeta q) (T i) • 𝟙 _) ∧
    (∀ X : Z q, Simple X → ∃ i, Nonempty (X ≅ (charge (C.c i)).obj)) ∧
    (∀ i j, ((charge (C.c i)).obj ≅ (charge (C.c j)).obj) → i = j) := by
  refine ⟨?_,?_,?_,fun i j e => C.c.injective (charge_distinct _ _ e)⟩
  · intro i j
    rw [m.link,phase_eval φ h pos,inverse_trace]
    have inv (a : ZMod q) : root (-a) = (root a)⁻¹ :=
      eq_inv_of_mul_eq_one_left (by rw [← root_add,neg_add_cancel,root_zero])
    rw [inv,root_add]
    rfl
  · intro i
    rw [m.turn,phase_eval φ h pos]
    exact (charge _).twist
  · intro X _
    obtain ⟨a,e⟩ := exhaustive X
    exact ⟨C.c.symm a,by rw [Equiv.apply_symm_apply]; exact e⟩

end
end WeylLib.Pointed
