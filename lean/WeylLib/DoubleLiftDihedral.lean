import WeylLib.DoubleLiftPartial
import Mathlib.GroupTheory.SpecificGroups.Dihedral
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-!
# Partial Fourier duality of dihedral doubles

The rotations are an abelian normal subgroup split by a reflection, and the
standard pairing of ℤ/n is invariant under inversion. Both even and odd
rotation orders are allowed.
-/

namespace WeylLib.Topo.DoubleRep.Dihedral

open CategoryTheory WeylLib.Ribbon.Loop DihedralGroup ZMod AddChar
noncomputable section
variable {n : ℕ} [NeZero n]

/-- Projection onto the reflection complement. -/
def proj : DihedralGroup n →* DihedralGroup n where
  toFun x := match x with
    | r _ => r 0
    | sr _ => sr 0
  map_one' := rfl
  map_mul' := by rintro (i|i) (j|j) <;> simp [-r_zero]

/-- Rotation coordinate in the form s^k r^i. -/
def index : DihedralGroup n → ZMod n
  | r i | sr i => i

/-- The standard character of the product of two rotation coordinates. -/
def pair (a b : DihedralGroup n) : ℂˣ :=
  Units.mk0 (stdAddChar (index a * index b)) (by
    rw [stdAddChar_apply]; exact Circle.coe_ne_zero _)

omit [NeZero n] in
lemma rotation {a : DihedralGroup n} (h : proj a = 1) : ∃ i, a = r i := by
  cases a with
  | r i => exact ⟨i,rfl⟩
  | sr i => exact absurd h (by simp [proj,one_def,-r_zero])

/-- Rotations of a regular polygon with the standard pairing. -/
def pairing (n : ℕ) [NeZero n] : Pairing (DihedralGroup n) where
  proj := proj
  idem := by rintro (i|i) <;> rfl
  comm a b ha hb := by
    obtain ⟨i,rfl⟩ := rotation ha
    obtain ⟨j,rfl⟩ := rotation hb
    simp [add_comm]
  β := pair
  mul a b c ha hb hc := by
    obtain ⟨i,rfl⟩ := rotation ha
    obtain ⟨j,rfl⟩ := rotation hb
    apply Units.ext
    simp [pair,index,add_mul,map_add_eq_mul]
  symm a b _ _ := by simp [pair,mul_comm]
  invariant a b t ha hb := by
    obtain ⟨i,rfl⟩ := rotation ha
    obtain ⟨j,rfl⟩ := rotation hb
    cases t <;> simp [pair,index,source]
  nondegenerate a ha all := by
    obtain ⟨i,rfl⟩ := rotation ha
    have h := congrArg Units.val (all (r 1) rfl)
    simp only [pair,index,mul_one,Units.val_mk0,Units.val_one] at h
    rw [show i = 0 from injective_stdAddChar (h.trans (map_zero_eq_one _).symm),r_zero]

/-- The partial electric-magnetic exchange on every dihedral group,
including the nonabelian groups with odd and even rotation orders. -/
theorem braided (n : ℕ) [NeZero n] :
    (pairing n).lift.functor.IsEquivalence ∧ Nonempty (pairing n).lift.functor.Braided :=
  (pairing n).braided

end
end WeylLib.Topo.DoubleRep.Dihedral
