import WeylLib.TwistedMatrix
import WeylLib.TwistedMonomialObstruction

/-!
# Obstructions for the matrix presentations of twisted doubles

The same bounds as for monomial charges, for simple objects given by matrices.
-/
open CategoryTheory MonoidalCategory
noncomputable section

namespace WeylLib.Cohomology.TwistedDouble.MatrixData.Realization
open WeylLib.Topo WeylLib.Topo.DoubleRep.Scalar PointedData RibbonCheck
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  {r : ℕ} {D : MatrixData G (Fin r)} {z : ℂ}
  {X : Fin r → TwistedDouble ω} {fusion : Fin r → Fin r → Fin r → ℕ}
  (R : D.Realization z X fusion)

include R in
theorem simples :
    Simples X D.dim fusion (fun i => eval z (D.T i)) (fun i j => eval z (D.S i j)) :=
  ⟨R.simple,R.complete,R.distinct,R.dimension,R.channels,R.spin,R.link⟩

include R in
/-- The spin of `X i` is the `k`-th power of a primitive `n`-th root of unity,
with `0 < k < n`. -/
theorem not_occurs_of_phase (v : Fin r → ℕ) (i : Fin r) (present : v i ≠ 0)
    {n : ℕ} (primitive : IsPrimitiveRoot z n) {phi : Value}
    (root : eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (k : ℕ) (hk : 0 < k) (lt : k < n)
    (check : RibbonCheck.mul phi (power k) (one phi) = D.T i) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  apply R.simples.not_occurs_of_spin v i present
  rw [← check, (WeylLib.Topo.DoubleRep.Scalar.product z root pos _ _
    (by simp [PointedData.one]; omega)).2,one_eval,mul_one,power_eval]
  exact primitive.pow_ne_one_of_pos_of_lt hk.ne' lt

variable [NeZero r] (unit : ∀ i, fusion 0 i i = 1) (v : Fin r → ℕ)

include R unit in
theorem not_occurs_of_vacuum (bad : v 0 ≠ 1) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A :=
  R.simples.not_occurs_of_vacuum unit v bad

include R unit in
theorem not_occurs_of_dimension
    (bad : (∑ i, v i * D.dim i)^2 ≠ ∑ i, (D.dim i)^2) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A :=
  R.simples.not_occurs_of_dimension unit v bad

include R unit in
theorem not_occurs_of_product (i j : Fin r)
    (bad : (∑ k, v k * fusion k j i) < v i * v j) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A :=
  R.simples.not_occurs_of_product unit v i j bad

include R unit in
theorem not_occurs_of_gram (x : Fin r → ℚ)
    (bad : (∑ i, ∑ j, x i * x j * (∑ k, v k * fusion k j i : ℕ)) <
      (∑ i, x i * v i)^2) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A :=
  R.simples.not_occurs_of_gram unit v x bad

end WeylLib.Cohomology.TwistedDouble.MatrixData.Realization
end
