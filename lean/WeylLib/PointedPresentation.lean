import WeylLib.PointedTrace
import WeylLib.PointedCentralLift
import WeylLib.PointedTensor

/-! Compose the categorical constructions with the supplied finite chart. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology
open WeylLib.Topo.DoubleRep RibbonCheck
noncomputable section
variable {q : ℕ} [NeZero q] {I B : Type}

theorem fusionPresentation (C : Chart q I) :
    (letI := (double q).braided; Nonempty (Realize.functor q).Braided) ∧
    (Realize.functor q).IsEquivalence ∧ (Realize.functor q).Linear ℂ ∧
    ∀ i j, Nonempty ((charge (C.c i)).obj ⊗ (charge (C.c j)).obj ≅
      (charge (C.c (C.product i j))).obj) := by
  refine ⟨⟨Realize.braided q⟩,inferInstance,inferInstance,?_⟩
  intro i j
  rw [C.product_eq]
  exact ⟨Realize.fusion _ _⟩

theorem dimensions (C : Chart q I) (φ : Value) (d : I → Value) (total : Value)
    (hd : ∀ i, d i = 1 :: List.replicate (φ.length - 1) 0)
    (ht : total = (q:ℚ) :: List.replicate (φ.length - 1) 0) :
    (∀ i, TwistedDouble.trace (charge (C.c i)).obj (𝟙 _) = Scalar.eval (zeta q) (d i)) ∧
    (∀ i, Topo.FusionCategory.fpdim (charge (C.c i)).obj = 1) ∧
    Scalar.eval (zeta q) total = q ∧
    (∑ i, Topo.FusionCategory.fpdim (C := Z q)
      (Topo.FusionCategory.representative i) ^ 2) = (q:ℝ)^2 := by
  refine ⟨?_,?_,?_,?_⟩
  · intro i
    rw [TwistedDouble.trace_id,hd]
    change (Fintype.card Unit : ℂ) = _
    simp [Scalar.eval,Scalar.zero]
  · intro i
    change (Fintype.card Unit : ℝ) = _
    simp
  · simp [ht,Scalar.eval,Scalar.zero]
  · rw [TwistedDouble.global_dimension]
    rw [Fintype.card_congr (Multiplicative.toAdd (α := ZMod q)),ZMod.card]

variable {C : Chart q I} {p : I → I} {v w : I → ℕ} {S : C.Support v}
variable {b : I → B} {m : B → B → B} [DecidableEq B]

open scoped Classical in
theorem boundary (T : S.Branch b m) (branches : I → B → ℕ) (fusion : B → B → B → ℕ)
    (hb : ∀ i x, branches i x = if b i = x then 1 else 0)
    (hf : ∀ x y z, fusion x y z = if m x y = z then 1 else 0) :
    let D := S.orbit
    let X := fun x => D.free (C.c (T.rep x))
    D.H = S.subgroup ∧
    Nonempty (D.RightModule ≌ Action D.H) ∧
    D.TensorModel ∧
    Nonempty D.equivalence.functor.Monoidal ∧
    (∀ M N P : D.RightModule, Nonempty ((M ⊗ N ⟶ P) ≃ D.Balanced M N P)) ∧
    (∀ x y z h k,
      D.phase h y * D.phase (D.carry x y * h * k) z * D.twist.phase x y z =
        D.phase k z * D.phase h (y*z)) ∧
    (∀ x, Simple (X x)) ∧
    (∀ M : D.RightModule, Simple M → ∃ x, Nonempty (M ≅ X x)) ∧
    (∀ x y, Nonempty (X x ≅ X y) ↔ x = y) ∧
    (∀ i x, branches i x ≤ 1 ∧ (branches i x = 1 ↔ Nonempty (D.free (C.c i) ≅ X x))) ∧
    (∀ x y z, fusion x y z ≤ 1 ∧ (fusion x y z = 1 ↔ Nonempty (X x ⊗ X y ≅ X z))) := by
  intro D X
  refine ⟨QuotientGroup.ker_mk' _,⟨D.actionEquivalence⟩,D.tensorModel,
    ⟨D.monoidal⟩,fun M N P => ⟨Orbit.balancedTensor M N P⟩,
    D.balanced_associator,fun x => D.simple_free _,?_,?_,?_,?_⟩
  · intro M _
    obtain ⟨a,⟨e⟩⟩ := D.all_simples M
    obtain ⟨x,h⟩ := T.labels.surjective (D.π a)
    exact ⟨x,⟨e ≪≫ ((D.free_iso _ _).mpr h.symm).some⟩⟩
  · intro x y
    exact (D.free_iso _ _).trans T.labels.injective.eq_iff
  · intro i x
    rw [hb]
    refine ⟨by split <;> decide,?_⟩
    simp only [ite_eq_left_iff, Nat.zero_ne_one, imp_false, not_not]
    exact (T.labels.injective.eq_iff.symm.trans (by rw [T.image]; exact (D.free_iso _ _).symm))
  · intro x y z
    rw [hf]
    refine ⟨by split <;> decide,?_⟩
    simp only [ite_eq_left_iff, Nat.zero_ne_one, imp_false, not_not]
    rw [← T.labels.injective.eq_iff,T.product]
    let e := D.fusion (C.c (T.rep x)) (C.c (T.rep y))
    have t := D.free_iso (C.c (T.rep x) * C.c (T.rep y)) (C.c (T.rep z))
    rw [map_mul] at t
    exact t.symm.trans ⟨fun f => ⟨e ≪≫ f.some⟩,fun f => ⟨e.symm ≪≫ f.some⟩⟩

end
end WeylLib.Pointed
