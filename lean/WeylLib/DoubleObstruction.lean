import WeylLib.BoundaryObstruction
import WeylLib.DoubleTraceCertificate

/-!
# Every condensable algebra in an untwisted double has trivial twist

The trace of left multiplication is cyclic and invariant under the group
action. Braided commutativity then makes it insensitive to twisting one
input of a product. A nonzero channel generates the regular module, so
the difference between the twist and identity must vanish.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory MonObj
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  (A : CondensableAlgebra (DoubleRep G))

private abbrev leftMul : A.X.carrier →ₗ[ℂ] Module.End ℂ A.X.carrier :=
  TensorProduct.curry (lin μ[A.X])

private def regularTrace : A.X.carrier →ₗ[ℂ] ℂ :=
  (LinearMap.trace ℂ A.X.carrier).comp (leftMul A)

private theorem mul_leftMul (x y : A.X.carrier) :
    leftMul A (leftMul A x y) = (leftMul A x).comp (leftMul A y) := by
  apply LinearMap.ext
  intro z
  exact congrArg (fun f => lin f ((x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)) (MonObj.mul_assoc A.X)

private theorem regularTrace_swap (x y : A.X.carrier) :
    regularTrace A (leftMul A x y) = regularTrace A (leftMul A y x) := by
  rw [regularTrace,LinearMap.comp_apply,LinearMap.comp_apply,mul_leftMul,mul_leftMul,
    LinearMap.trace_comp_comm']

private theorem regularTrace_act (t : G) (x : A.X.carrier) :
    regularTrace A (A.X.data.act t x) = regularTrace A x := by
  have eq : leftMul A (A.X.data.act t x) =
      (A.X.data.act t).comp ((leftMul A x).comp (A.X.data.act t⁻¹)) := by
    apply LinearMap.ext
    intro y
    have h := (μ[A.X]).property.2 t (x ⊗ₜ[ℂ] A.X.data.act t⁻¹ y)
    change lin μ[A.X] (TensorProduct.map (A.X.data.act t) (A.X.data.act t)
      (x ⊗ₜ[ℂ] A.X.data.act t⁻¹ y)) = _ at h
    erw [TensorProduct.map_tmul, A.X.data.product _ _ y (A.X.mem _), inv_mul_cancel,
      A.X.data.identity _ (A.X.mem _)] at h
    exact h
  have cancel : ((leftMul A x).comp (A.X.data.act t⁻¹)).comp (A.X.data.act t) =
      leftMul A x := by
    ext y
    rw [LinearMap.comp_apply,LinearMap.comp_apply,A.X.data.product _ _ y (A.X.mem _),
      mul_inv_cancel,A.X.data.identity _ (A.X.mem _)]
  rw [regularTrace,LinearMap.comp_apply,LinearMap.comp_apply,eq,LinearMap.trace_comp_comm',
    cancel]

private theorem regularTrace_twist (x y : A.X.carrier) :
    regularTrace A (leftMul A y (A.X.data.twist x)) = regularTrace A (leftMul A y x) := by
  conv_rhs => rw [← A.X.data.total x (A.X.mem _)]
  simp only [DoubleModule.twist,LinearMap.sum_apply,LinearMap.comp_apply,map_sum]
  apply Finset.sum_congr rfl
  intro t _
  have comm := congrArg (fun f => lin f (y ⊗ₜ[ℂ] A.X.data.act t (A.X.data.grade t x)))
    (IsCommMonObj.mul_comm A.X)
  change lin μ[A.X] (DoubleModule.crossing A.X.data A.X.data
    (y ⊗ₜ[ℂ] A.X.data.act t (A.X.data.grade t x))) =
    leftMul A y (A.X.data.act t (A.X.data.grade t x)) at comm
  have graded : A.X.data.grade t (A.X.data.act t (A.X.data.grade t x)) =
      A.X.data.act t (A.X.data.grade t x) := by
    simpa [WeylLib.Ribbon.Loop.source,A.X.data.orthogonal t t x (A.X.mem _)] using
      A.X.data.covariance t t (A.X.data.grade t x) (A.X.mem _)
  have cross := DoubleModule.cross_grade A.X.data A.X.data y (A.X.mem _) t
    (y := A.X.data.act t (A.X.data.grade t x))
  rw [graded] at cross
  rw [cross] at comm
  have nat := (μ[A.X]).property.2 t (A.X.data.grade t x ⊗ₜ[ℂ] y)
  change lin μ[A.X] (TensorProduct.map (A.X.data.act t) (A.X.data.act t)
    (A.X.data.grade t x ⊗ₜ[ℂ] y)) = A.X.data.act t (leftMul A (A.X.data.grade t x) y) at nat
  erw [TensorProduct.map_tmul] at nat
  rw [← comm,nat,regularTrace_act,regularTrace_swap]

private theorem regularTrace_ne_zero : regularTrace A ≠ 0 := by
  have : Nontrivial A.X.carrier := by
    by_contra! h
    exact A.unit_ne_zero (hom_ext fun _ => Subsingleton.elim _ _)
  let u := lin η[A.X] (1 : ℂ)
  have hu : leftMul A u = LinearMap.id := by
    apply LinearMap.ext
    intro x
    have h := congrArg (fun f => lin f ((1 : ℂ) ⊗ₜ[ℂ] x)) (MonObj.one_mul A.X)
    exact h.trans (one_smul ℂ x)
  intro e
  have eq : regularTrace A u = 0 := by rw [e]; rfl
  rw [regularTrace, LinearMap.comp_apply,hu,LinearMap.trace_id] at eq
  exact (Nat.cast_ne_zero.mpr (Module.finrank_pos (R := ℂ) (M := A.X.carrier)).ne') eq

/-- No subgroup presentation or classification of the algebra is needed. -/
theorem condensable_twist : modular.twist.hom.app A.X = 𝟙 A.X := by
  by_contra ne
  let f : A.X ⟶ A.X := (show A.X ⟶ A.X from modular.twist.hom.app A.X) - 𝟙 A.X
  obtain ⟨s,hs⟩ := A.generates (show f ≠ 0 from sub_ne_zero.mpr ne)
  have h : (regularTrace A).comp (lin (A.X ◁ f ≫ μ[A.X])) = 0 := by
    apply TensorProduct.ext'
    intro y x
    change regularTrace A (lin μ[A.X] (TensorProduct.map LinearMap.id (lin f)
      (y ⊗ₜ[ℂ] x))) = 0
    rw [TensorProduct.map_tmul]
    change regularTrace A (leftMul A y (lin (show A.X ⟶ A.X from modular.twist.hom.app A.X) x - x)) = 0
    rw [twist_formula, map_sub,map_sub,regularTrace_twist,sub_self]
  apply regularTrace_ne_zero A
  apply LinearMap.ext
  intro x
  have eq := LinearMap.congr_fun h (lin s x)
  change regularTrace A (lin (s ≫ A.X ◁ f ≫ μ[A.X]) x) = 0 at eq
  rw [hs,lin_id] at eq
  exact eq

theorem TraceTable.Realization.not_occurs_of_spin {I : Type} [DecidableEq I]
    {D : TraceTable G I} (R : D.Realization) (v : I → ℕ) (i : I)
    (present : v i ≠ 0) (bad : D.T i ≠ 1) :
    ¬ ∃ B, BoundaryObstruction.Occurs (fun j => TraceTable.simpleObject (R.labels j)) v B := by
  rintro ⟨B,h⟩
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero ((h i).trans_ne present))
  obtain ⟨f,hf⟩ := exists_ne (0 : TraceTable.simpleObject (R.labels i) ⟶ B.X)
  have eq := modular.twist.hom.naturality f
  simp only [Functor.id_map, condensable_twist B.toCondensableAlgebra, R.spin_eq,
    Linear.smul_comp, Category.id_comp] at eq
  exact bad (smul_left_injective ℂ hf (eq.symm.trans (one_smul ℂ f).symm))

open RibbonCheck in
theorem TraceInput.not_occurs_of_phase {r n : ℕ} (D : TraceInput G r) {z : ℂ}
    (R : (D.table z).Realization) (v : Fin r → ℕ) (i : Fin r)
    (present : v i ≠ 0) (primitive : IsPrimitiveRoot z n) {phi : Value}
    (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (k : ℕ) (hk : 0 < k) (lt : k < n)
    (check : RibbonCheck.mul phi (List.replicate k 0 ++ [1]) (TraceInput.natVal phi 1) = D.T i) :
    ¬ ∃ B, BoundaryObstruction.Occurs (fun j => TraceTable.simpleObject (R.labels j)) v B := by
  apply R.not_occurs_of_spin v i present
  change Scalar.eval z (D.T i) ≠ 1
  rw [← check, (Scalar.product z root pos _ _ (by
    simp only [TraceInput.natVal,List.length_cons,List.length_replicate]; omega)).2,
    TraceInput.evalNat,Scalar.append,Scalar.zero]
  simpa [Scalar.eval] using primitive.pow_ne_one_of_pos_of_lt hk.ne' lt

end
end WeylLib.Topo.DoubleRep
