import WeylLib.TwistedSubgroup
import WeylLib.FreeMonoidal
import WeylLib.SimpleModule

/-! The simple boundary modules are free modules on representatives
of the support cosets. Their product is the actual coequalizer over
the subgroup algebra, through strong monoidality of induction. -/
namespace WeylLib.Cohomology.TwistedDouble.PointedData.SubgroupData
open CategoryTheory MonoidalCategory Limits Graded Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
open scoped WeylLib.Topo.CondensableAlgebra
noncomputable section

variable {G H I B : Type} [Group G] [Group H] [Fintype G] [DecidableEq G]
  [Fintype H] [DecidableEq H] [DecidableEq I] [DecidableEq B]
  {n : ℕ} {z : ℂˣ} {phi : Value} {D : PointedData G I} {T : SubgroupData I H}

structure Columns (T : SubgroupData I H) (D : PointedData G I)
    (image : I → B) (rep : B → I) (branch : I → B → ℕ) (fusion : B → B → B → ℕ) : Prop where
  right_inv : ∀ x, image (rep x) = x
  cosets : ∀ i j, Fintype.card {k // i = D.product (T.label k) j} =
    if image i = image j then 1 else 0
  branches : ∀ i x, branch i x = if image i = x then 1 else 0
  products : ∀ x y u, fusion x y u = if image (D.product (rep x) (rep y)) = u then 1 else 0

structure Boundary {ω : Twist G} (A : CondensableAlgebra (TwistedDouble ω))
    (X : I → TwistedDouble ω) (rep : B → I)
    (branch : I → B → ℕ) (fusion : B → B → B → ℕ) : Prop where
  simple : ∀ x, Simple (A.freeObj (X (rep x)))
  weight : ∀ x, A.weight (A.freeObj (X (rep x))) = 1
  complete : ∀ M : A.Modules, Simple M → ∃ x, Nonempty (M ≅ A.freeObj (X (rep x)))
  distinct : ∀ x y, (A.freeObj (X (rep x)) ≅ A.freeObj (X (rep y))) → x = y
  branching : ∀ i x, Module.finrank ℂ (A.freeObj (X i) ⟶ A.freeObj (X (rep x))) = branch i x
  product : ∀ x y u, Module.finrank ℂ (A.freeObj (X (rep x)) ⊗ A.freeObj (X (rep y)) ⟶
    A.freeObj (X (rep u))) = fusion x y u

namespace Valid
variable (t : T.Valid D n) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
  (one : Fintype.card {j // T.label 1 = T.label j} = 1) (size : Fintype.card H = Fintype.card G)

theorem free_rank (i j : I) :
    let A := (t.algebra h ζ one size).toCondensableAlgebra
    Module.finrank ℂ (A.freeObj (h.X ζ i) ⟶ A.freeObj (h.X ζ j)) =
      Fintype.card {k // i = D.product (T.label k) j} := by
  intro A
  classical
  let e : H × Unit ≃ H := ⟨Prod.fst,fun x => (x,()),fun _ => rfl,fun _ => rfl⟩
  let basis := (t.support h ζ).eig.tensor (Eigenbasis.charge (h.charge ζ j))
  refine (A.freeHomLinear (h.X ζ i) (A.freeObj (h.X ζ j))).finrank_eq.trans ?_
  refine (basis.multiplicity (h.charge ζ i)).trans ?_
  refine Fintype.card_congr (Equiv.subtypeEquiv e ?_)
  rintro ⟨k,⟨⟩⟩
  change (D.flux i = D.flux (T.label k) * D.flux j ∧ (h.charge ζ i).χ =
    fun x => gamma (h.twist ζ) (D.flux (T.label k)) (D.flux j) x *
      ((h.charge ζ (T.label k)).χ x * (h.charge ζ j).χ x)) ↔ i = D.product (T.label k) j
  rw [funext (h.tensor_character ζ (T.label k) j),h.flux_product]
  exact same_label h ζ i _

theorem boundary (r : D.Realization z (h.X ζ))
    {image : I → B} {rep : B → I} {branch : I → B → ℕ} {fusion : B → B → B → ℕ}
    (c : T.Columns D image rep branch fusion) :
    Boundary (t.algebra h ζ one size).toCondensableAlgebra (h.X ζ) rep branch fusion := by
  let A := (t.algebra h ζ one size).toCondensableAlgebra
  let F := fun i => A.freeObj (h.X ζ i)
  have rank (i j : I) : Module.finrank ℂ (F i ⟶ F j) =
      if image i = image j then 1 else 0 :=
    (t.free_rank h ζ one size i j).trans (c.cosets _ _)
  have simple (i : I) : Simple (F i) :=
    A.simple_of_rank _ ((rank i i).trans (ite_eq_left rfl))
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  have iso (i j : I) : Nonempty (F i ≅ F j) ↔ image i = image j := by
    let _ := simple i
    let _ := simple j
    rw [← finrank_hom_simple_simple_eq_one_iff ℂ,rank]
    simp
  refine ⟨fun x => simple _,?_,?_,?_,?_,?_⟩
  · intro x
    change (Fintype.card (H × Unit) : ℝ) / Fintype.card H = 1
    rw [Fintype.card_prod,Fintype.card_unique (α := Unit),mul_one]
    exact div_self (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  · intro M _
    obtain ⟨i,⟨e⟩⟩ := A.free_exhaustive _ r.complete simple M
    exact ⟨image i,⟨e ≪≫ ((iso i _).mpr (c.right_inv _).symm).some⟩⟩
  · intro x y e
    exact (c.right_inv x).symm.trans (((iso _ _).mp ⟨e⟩).trans (c.right_inv y))
  · intro i x
    exact (rank i (rep x)).trans (by rw [c.right_inv,c.branches])
  · intro x y u
    let := A.freeMonoidal
    let e := Functor.Monoidal.μIso A.free (h.X ζ (rep x)) (h.X ζ (rep y)) ≪≫
      A.free.mapIso (r.fusion (rep x) (rep y)).some
    exact (Linear.homCongr ℂ e (Iso.refl (F (rep u)))).finrank_eq.trans
      ((rank _ (rep u)).trans (by rw [c.right_inv,c.products]))

end Valid
end
end WeylLib.Cohomology.TwistedDouble.PointedData.SubgroupData
