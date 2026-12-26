import WeylLib.ChiralTwist
import WeylLib.ChiralTrace

namespace WeylLib.Chiral
noncomputable section
namespace Symbols
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]
    {D : Symbols L} {B : Crossing L ℂ} (s : D.BraidLaw B) (r : D.Rotation)
    (unit : D.twist 0 = 1)

include s in
theorem reverseMonodromy {i j k : L} (hn : D.N i j k = true) :
    (D.R i j k * D.R j i k) * (B i j k * B j i k) = 1 := by
  have hn' := (s.commute j i k).trans hn
  rw [mul_mul_mul_comm,s.inverse,s.inverse]
  simp [line,hn,hn']

include s r unit in
theorem Rotation.paired : (D.paired B).Rotation := by
  have vac (a : L) : D.N a 0 a = true := (s.right_vacuum a a).mpr rfl
  have quiet (a : L) : D.R a 0 a * D.R 0 a a = 1 := by
    apply mul_right_cancel₀ (r.nonzero a)
    simpa only [unit,mul_one,one_mul] using r.balance a 0 a (vac a)
  have mute (a : L) : B a 0 a * B 0 a a = 1 := by
    simpa only [quiet,one_mul] using reverseMonodromy s (vac a)
  constructor
  · intro i
    exact div_ne_zero (r.nonzero _) (r.nonzero _)
  · intro i j k hn
    obtain ⟨h₁,h₂⟩ := Bool.and_eq_true_iff.mp hn
    simp only [Symbols.paired]
    rw [← mul_div_mul_comm,← mul_div_assoc,div_eq_div_iff
      (mul_ne_zero (r.nonzero _) (r.nonzero _)) (r.nonzero _),
      ← r.balance _ _ _ h₁,← r.balance _ _ _ h₂]
    linear_combination
      (D.R i.1 j.1 k.1 * D.R j.1 i.1 k.1 * (D.twist i.1 * D.twist j.1) *
      (D.twist i.2 * D.twist j.2)) * reverseMonodromy s h₂
  · rintro ⟨a,b⟩ ne
    by_cases ha : a = 0
    · have hb : b ≠ 0 := fun eq => ne (by subst a b; rfl)
      obtain ⟨j,k,hn,bad⟩ := r.detect b hb
      refine ⟨(0,j),(a,k),Bool.and_eq_true_iff.mpr ⟨vac a,hn⟩,?_⟩
      change D.R a 0 a * B b j k * (D.R 0 a a * B j b k) ≠ 1
      rw [mul_mul_mul_comm,quiet,one_mul]
      intro eq
      exact bad (by simpa only [eq,mul_one] using reverseMonodromy s hn)
    · obtain ⟨j,k,hn,bad⟩ := r.detect a ha
      refine ⟨(j,0),(k,b),Bool.and_eq_true_iff.mpr ⟨hn,vac b⟩,?_⟩
      change D.R a j k * B b 0 b * (D.R j a k * B 0 b b) ≠ 1
      rw [mul_mul_mul_comm,mute,mul_one]
      exact bad

end Symbols

namespace Input
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same

variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)

abbrev TurnCheck (n : ℕ) :=
  C.twist 0 = 1 ∧
  (∀ a b, C.twist a * spin W b a ≐ C.twist b) ∧
  (∀ i, i ≠ 0 → ∃ j k, C.N i j k = true ∧
    ∃ t : Fin n, 0 < t.val ∧ C.R i j k * C.R j i k ≐ power (generator p) t.val)

variable {z : ℂ} {n : ℕ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
   (hz : IsPrimitiveRoot z n) (check : C.TurnCheck W n)

include root check in
theorem spin_formula (i j : Fin r) :
    (C.symbols z).twist i / (C.symbols z).twist j = eval z (spin W i j) ∧
    (C.symbols z).twist j ≠ 0 := by
  have eq (a b) : (C.symbols z).twist a * eval z (spin W b a) = (C.symbols z).twist b := by
    simpa only [symbols,eval_mul root] using eval_same (z := z) (check.2.1 a b)
  have nz : (C.symbols z).twist j ≠ 0 :=
    left_ne_zero_of_mul_eq_one ((eq j 0).trans (by simp [symbols,check.1]))
  exact ⟨(div_eq_iff nz).mpr ((eq j i).symm.trans (mul_comm _ _)),nz⟩

include root check hz in
theorem rotation (h : C.Realizes W z) : (C.symbols z).Rotation := by
  refine ⟨fun i => (C.spin_formula W root check i i).2,(Symbols.Realization.coherence h).ribbon.balance,?_⟩
  intro i hi
  obtain ⟨j,k,hn,t,ht,eq⟩ := check.2.2 i hi
  refine ⟨j,k,hn,?_⟩
  have e := eval_same (z := z) eq
  simp only [eval_mul root,power_eval root,generator_eval root] at e
  intro one
  exact (Nat.not_dvd_of_pos_of_lt ht t.isLt) ((hz.pow_eq_one_iff_dvd _).mp (e.symm.trans one))

end Input
end
end WeylLib.Chiral
