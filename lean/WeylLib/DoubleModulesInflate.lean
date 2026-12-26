import WeylLib.DoubleModulesCorner

namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

namespace Electric

/-- A G-graded space is a graded summand of a double representation:
translate the grading along a regular copy of G and keep the identity fibre. -/
def inflate (X : VecG G) : DoubleRep G where
  carrier := G → X.V
  data := {
    space := ⊤
    grade a := LinearMap.pi (fun g => (X.op (source a g)).comp (LinearMap.proj g))
    act t := LinearMap.pi (fun g => LinearMap.proj (t*g))
    grade_mem := by simp
    act_mem := by simp
    total v _ := by
      funext g
      rw [Finset.sum_apply]
      let e : G ≃ G := (Equiv.mulLeft g⁻¹).trans (Equiv.mulRight g)
      exact (Equiv.sum_comp e (fun a => X.op a (v g))).trans (X.laws.1 _)
    orthogonal a b v _ := by
      funext g
      change X.op (source a g) (X.op (source b g) (v g)) = _
      simp only [X.laws.2,show source a g = source b g ↔ a = b by simp [source]]
      split <;> rfl
    identity v _ := by
      funext g
      exact congrArg v (one_mul g)
    product t u v _ := by
      funext g
      exact congrArg v (mul_assoc t u g).symm
    covariance a t v _ := by
      funext g
      exact congrArg (fun b => X.op b (v (t*g))) (source_mul a t g).symm }
  full := rfl

theorem inject_grade (X : VecG G) (a : G) (v : X.V) :
    (inflate X).data.grade a (Pi.single 1 v) = Pi.single 1 (X.op a v) := by
  funext g
  change X.op (source a g) ((Pi.single 1 v : G → X.V) g) = _
  by_cases hg : g = 1
  · simp [hg,source]
  · simp [Pi.single_eq_of_ne hg]

theorem evaluate_grade (X : VecG G) (a : G) (v : G → X.V) :
    ((inflate X).data.grade a v : G → X.V) 1 = X.op a (v 1) := by
  change X.op (source a 1) (v 1) = _
  simp [source]

end Electric

namespace Magnetic

/-- An ordinary representation is a double representation supported at grade one. -/
def inflate (X : RepG G) : DoubleRep G where
  carrier := X.V
  data := {
    space := ⊤
    grade a := if a = 1 then LinearMap.id else 0
    act := X.op
    grade_mem := by simp
    act_mem := by simp
    total v _ := by
      simp only [← LinearMap.sum_apply]
      simp
    orthogonal a b v _ := by
      by_cases h : b = 1
      · subst b; split <;> simp_all
      · simp [h]
    identity v _ := X.laws.1 v
    product t u v _ := X.laws.2 t u v
    covariance a t v _ := by
      have h : source a t = 1 ↔ a = 1 := by
        rw [source,mul_eq_one_iff_eq_inv,inv_mul_eq_iff_eq_mul,mul_inv_cancel]
      simp only [h]
      split <;> simp }
  full := rfl

end Magnetic
end
end WeylLib.Topo.DoubleRep.BoundaryData
