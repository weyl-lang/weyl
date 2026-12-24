import WeylLib.TwistedDual

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

theorem scale_inverse (ω : Twist G) (g : G) :
    scale ω g g⁻¹ = ω.theta g g g⁻¹ := by
  have e : conjugate g g⁻¹ = g := by simp [conjugate,mul_assoc]
  have f : conjugate g g = g := by simp [conjugate]
  rw [scale,gamma,conj_inv,e,theta,f,mul_inv_cancel]
  simp [conjugate,inverse_phase]

theorem undo_row (X : TwistedDouble ω) (g : G) (j i : X.1.I) :
    act X g j i = ↑(ω.theta (X.1.deg j) g g⁻¹) * undo X g⁻¹ j i := by
  calc
    _ = (act X g * act X g⁻¹ * undo X g⁻¹) j i := by
      rw [Matrix.mul_assoc,act_undo,Matrix.mul_one]
    _ = _ := by
      rw [Matrix.mul_apply]
      simp only [projective,mul_inv_cancel,act_one,Matrix.one_apply,mul_ite,mul_one,
        mul_zero,ite_mul,zero_mul,Finset.sum_ite_eq,Finset.mem_univ,ite_true]

theorem turn_dual (X : TwistedDouble ω) (i j : X.1.I) :
    (turn (dualObject X)).mat i j = (turn X).mat j i := by
  change (↑(scale ω (X.1.deg i) (X.1.deg i)⁻¹) * undo X (X.1.deg i)⁻¹ j i) =
    act X (X.1.deg j) j i
  rw [scale_inverse,undo_row]
  by_cases h : X.1.deg i = X.1.deg j
  · rw [h]
  have hz : undo X (X.1.deg i)⁻¹ j i = 0 := by
    by_contra hn
    exact h (by simpa [conjugate,mul_assoc] using (undo_shift X _ j i hn).symm)
  have z : (turn X).mat j i = 0 := not_not.mp (mt ((turn X).preserves j i) (Ne.symm h))
  rw [hz,mul_zero,← undo_row]
  exact z.symm

variable [Fintype G] [DecidableEq G]

theorem rotation_cap (X : TwistedDouble ω) :
    rotation (dualObject X) ▷ X ≫ cap X = dualObject X ◁ rotation X ≫ cap X := by
  apply Center.ext
  apply Map.ext
  rintro ⟨i,j⟩ ⟨⟩
  change X.1.I at i j
  change (∑ r : X.1.I × X.1.I, ((turn (dualObject X)).mat i r.1 *
    (if j = r.2 then (1:ℂ) else 0)) *
    (if r.1 = r.2 then weight ω (X.1.deg r.1) else 0)) =
    ∑ r : X.1.I × X.1.I, ((if i = r.1 then (1:ℂ) else 0) * (turn X).mat j r.2) *
    (if r.1 = r.2 then weight ω (X.1.deg r.1) else 0)
  simp [Fintype.sum_prod_type,ite_mul,mul_ite]
  erw [turn_dual]
  by_cases h : (turn X).mat j i = 0
  · simp [h]
  rw [(turn X).preserves j i h]

theorem rotation_dual (X : TwistedDouble ω) : rotation (Xᘁ) = (rotation X)ᘁ := by
  have step : rotation (Xᘁ) ▷ X ≫ ε_ X (Xᘁ) = (Xᘁ) ◁ rotation X ≫ ε_ X (Xᘁ) :=
    rotation_cap X
  have t := congrArg (tensorRightHomEquiv (Xᘁ) X (Xᘁ) (𝟙_ (TwistedDouble ω))) step
  rw [tensorRightHomEquiv_whiskerRight_comp_evaluation,
      tensorRightHomEquiv_whiskerLeft_comp_evaluation] at t
  exact (cancel_mono _).mp t

instance : Topo.FusionCategory (TwistedDouble ω) :=
  Topo.Split.fusion (dimension ω) (labelsExist ω).some Fintype.card_unit
    (fun X Y => Fintype.card_prod X.1.I Y.1.I)

instance modular : Topo.ModularCategory (TwistedDouble ω) where
  toFusionCategory := inferInstance
  twist := ribbonTwist ω
  balance := balanced
  dual_twist := rotation_dual
  nondegenerate X _h := nondegenerate X

end
end WeylLib.Cohomology.TwistedDouble
