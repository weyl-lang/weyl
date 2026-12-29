import WeylLib.TwistedMonomialObstructionTrace
import WeylLib.TwistedMonomialBoundary
import WeylLib.SymmetryObstruction
import WeylLib.DoubleModulesGram

/-!
# Obstructions for the monomial presentations of twisted doubles

All bounds refer to the actual list of simple objects of the center. In
particular the Gram bound below uses every simple module over a putative
algebra, without relying on a list of known boundaries.
-/
open CategoryTheory MonoidalCategory
noncomputable section

namespace WeylLib.Topo.LagrangianAlgebra
universe v u
variable {C : Type u} [M : ModularCategory.{v} C]

/-- The regular module is simple and contributes the product of its two
branching multiplicities to the full Gram matrix. -/
theorem regular_gram (A : LagrangianAlgebra C) :
    ∃ (n : ℕ) (b : Fin M.rank → Fin n → ℕ) (o : Fin n),
    (∀ i, b i o = A.multiplicity i) ∧
    ∀ i j, ∑ l, b i l * b j l = ∑ k, A.multiplicity k * Module.finrank ℂ
        (M.representative i ⟶ M.representative k ⊗ M.representative j) := by
  let B := A.toCondensableAlgebra
  obtain ⟨L⟩ := ModuleStructure.labels B
  have := ModuleStructure.regular_simple B
  obtain ⟨r,⟨e⟩⟩ := L.cover (Mod.regular B.X)
  have eq (a) : B.branch a (L.obj r) = A.multiplicity a := by
    unfold CondensableAlgebra.branch
    rw [← B.free_rank, (Linear.homCongr ℂ (Iso.refl _) e).finrank_eq, B.free_rank]
    rfl
  exact ⟨L.n,fun i j => B.branch i (L.obj j),r,eq,
    fun i j => (B.gram L i j).trans (A.tensor_count _ _)⟩

end WeylLib.Topo.LagrangianAlgebra

namespace WeylLib.Cohomology.TwistedDouble
open WeylLib.Topo
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G} {r : ℕ}

/-- What the obstructions use of a complete list of simple objects of the center,
whichever data presents them. -/
structure Simples (X : Fin r → TwistedDouble ω) (dim : Fin r → ℕ)
    (fusion : Fin r → Fin r → Fin r → ℕ) (T : Fin r → ℂ) (S : Fin r → Fin r → ℂ) : Prop where
  simple : ∀ i, Simple (X i)
  complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i)
  distinct : ∀ i j, (X i ≅ X j) → i = j
  dimension : ∀ i, FusionCategory.fpdim (X i) = dim i
  channels : ∀ i j k, Module.finrank ℂ (X i ⊗ X j ⟶ X k) = fusion i j k
  spin : ∀ i, rotation (X i) = T i • 𝟙 _
  link : ∀ i j, trace (X i ⊗ X j) ((β_ (X j) (X i)).inv ≫ (β_ (X i) (X j)).inv) = S i j

namespace Simples
variable {X : Fin r → TwistedDouble ω} {dim : Fin r → ℕ}
  {fusion : Fin r → Fin r → Fin r → ℕ} {T : Fin r → ℂ} {S : Fin r → Fin r → ℂ}

/-- A simple object with spin other than one does not occur in a boundary algebra. -/
theorem not_occurs_of_spin (R : Simples X dim fusion T S) (v : Fin r → ℕ) (i : Fin r)
    (present : v i ≠ 0) (bad : T i ≠ 1) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  rintro ⟨A,occurs⟩
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero ((occurs i).trans_ne present))
  obtain ⟨f,hf⟩ := exists_ne (0 : X i ⟶ A.X)
  have e := (ribbonTwist ω).hom.naturality f
  change f ≫ rotation A.X = rotation (X i) ≫ f at e
  rw [RegularTrace.trivial A.toCondensableAlgebra,R.spin,Category.comp_id,
    Linear.smul_comp,Category.id_comp] at e
  exact bad (smul_left_injective ℂ hf (e.symm.trans (one_smul ℂ f).symm))

variable [NeZero r] (R : Simples X dim fusion T S) (unit : ∀ i, fusion 0 i i = 1)
  (v : Fin r → ℕ)

private def model (R : Simples X dim fusion T S) (unit : ∀ i, fusion 0 i i = 1) :=
  Symmetry.ofTwisted X R.simple R.complete R.distinct
    (Symmetry.unit_of_channels X R.simple R.complete
      (fun i => (R.channels 0 i i).trans (unit i))) R.spin R.link

include R unit in
theorem not_occurs_of_vacuum (bad : v 0 ≠ 1) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A :=
  BoundaryObstruction.vacuum _ _ (R.model unit).unit.some bad

include R unit in
theorem not_occurs_of_dimension
    (bad : (∑ i, v i * dim i)^2 ≠ ∑ i, (dim i)^2) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  apply BoundaryObstruction.dimension X v inferInstance (R.model unit).labels
    (R.model unit).iso (fun i => (dim i : ℝ)) R.dimension
  exact_mod_cast bad

private theorem hom_symm (Y Z : TwistedDouble ω) :
    Module.finrank ℂ (Y ⟶ Z) = Module.finrank ℂ (Z ⟶ Y) := by
  let L := (labelsExist ω).some
  let p := ((TwistedDouble.dimension ω).semisimple Y).some
  let q := ((TwistedDouble.dimension ω).semisimple Z).some
  rw [L.gram p q,L.gram q p]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

include R unit in
private theorem gram {A : LagrangianAlgebra (TwistedDouble ω)}
    (h : BoundaryObstruction.Occurs X v A) :
    ∃ (n : ℕ) (b : Fin r → Fin n → ℕ) (o : Fin n),
    (∀ i, b i o = v i) ∧ ∀ i j, ∑ l, b i l * b j l = ∑ k, v k * fusion k j i := by
  let P := R.model unit
  have count (a) : A.multiplicity (P.labels a) = v a :=
    ((Linear.homCongr ℂ (P.iso a) (Iso.refl A.X)).finrank_eq).symm.trans (h a)
  obtain ⟨n,b,o,vac,eq⟩ := A.regular_gram
  refine ⟨n,fun i => b (P.labels i),o,fun i => (vac _).trans (count i),?_⟩
  intro i j
  rw [eq,← Equiv.sum_comp P.labels]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [count]
  exact congrArg (v k * ·) (((Linear.homCongr ℂ (P.iso i)
    (P.iso k ⊗ᵢ P.iso j)).finrank_eq).symm.trans
      ((hom_symm _ _).trans (R.channels k j i)))

include R unit in
theorem not_occurs_of_product (i j : Fin r)
    (bad : (∑ k, v k * fusion k j i) < v i * v j) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  rintro ⟨A,h⟩
  obtain ⟨n,b,o,vac,eq⟩ := R.gram unit v h
  apply bad.not_ge
  rw [← eq,← vac i,← vac j]
  exact Finset.single_le_sum (f := fun l => b i l * b j l)
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ o)

include R unit in
theorem not_occurs_of_gram (x : Fin r → ℚ)
    (bad : (∑ i, ∑ j, x i * x j * (∑ k, v k * fusion k j i : ℕ)) <
      (∑ i, x i * v i)^2) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  rintro ⟨A,h⟩
  obtain ⟨n,b,o,vac,eq⟩ := R.gram unit v h
  apply bad.not_ge
  calc
    _ = (∑ i, x i * b i o)^2 := by simp only [vac]
    _ ≤ ∑ l, (∑ i, x i * b i l)^2 :=
      Finset.single_le_sum (f := fun l => (∑ i, x i * b i l)^2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ o)
    _ = _ := by
      simp only [sq, ← eq, Nat.cast_sum, Nat.cast_mul, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ac_rfl

end Simples

namespace MonomialData.Realization
open WeylLib.Topo.DoubleRep.Scalar PointedData RibbonCheck
variable [NeZero r] {D : MonomialData G (Fin r)} {z : ℂ}
  {X : Fin r → TwistedDouble ω} {fusion : Fin r → Fin r → Fin r → ℕ}
  (R : D.Realization z X fusion) (unit : ∀ i, fusion 0 i i = 1) (v : Fin r → ℕ)

omit [NeZero r] in
include R in
theorem simples :
    Simples X D.dim fusion (fun i => eval z (D.T i)) (fun i j => eval z (D.S i j)) :=
  ⟨R.simple,R.complete,R.distinct,R.dimension,R.channels,R.spin,R.link⟩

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

omit [NeZero r] in
include R in
theorem not_occurs_of_phase (i : Fin r) (present : v i ≠ 0)
    {n : ℕ} {phi : Value} (h : D.Valid n phi) (primitive : IsPrimitiveRoot z n)
    (root : eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (bad : ∀ a, D.χ i a (D.flux i a) ≠ 0) :
    ¬ ∃ A, BoundaryObstruction.Occurs X v A := by
  rintro ⟨A,occurs⟩
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero ((occurs i).trans_ne present))
  obtain ⟨f,hf⟩ := exists_ne (0 : X i ⟶ A.X)
  have e := (ribbonTwist ω).hom.naturality f
  change f ≫ rotation A.X = rotation (X i) ≫ f at e
  rw [RegularTrace.trivial A.toCondensableAlgebra,R.spin,Category.comp_id,
    Linear.smul_comp,Category.id_comp] at e
  have one := smul_left_injective ℂ hf (e.symm.trans (one_smul ℂ f).symm)
  let a : Fin (D.dim i) := ⟨0,h.positive i⟩
  rw [← (h.spin i a).2, (WeylLib.Topo.DoubleRep.Scalar.product z root pos _ _
    (by simp [PointedData.one]; omega)).2,one_eval,mul_one,power_eval] at one
  exact primitive.pow_ne_one_of_pos_of_lt (bad a) (h.bounds i a _).2 one

end MonomialData.Realization
end WeylLib.Cohomology.TwistedDouble
end
