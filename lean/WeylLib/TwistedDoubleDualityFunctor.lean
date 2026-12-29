import WeylLib.TwistedDoubleDualityReverse

/-!
# The braided equivalence of an invertible bimodule category

The two projections from the category of correspondences are braided
equivalences. Inverting the left one and composing with the right one sends a
central object to the one which acts in the same way from the other side.
-/

namespace WeylLib.Cohomology.TwistedDouble.PointedBimodule

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}
  (B : PointedBimodule ω ω' K) [Fintype G] [Fintype H]

instance : (Pair.left B).asEquivalence.functor.Braided :=
  inferInstanceAs (Pair.left B).Braided

/-- The inverse of the left projection. -/
def lift : TwistedDouble ω ⥤ Pair B := (Pair.left B).asEquivalence.inverse

instance : B.lift.Monoidal := (Pair.left B).asEquivalence.inverseMonoidal

instance : B.lift.Braided := Topo.ModularCategory.braidedInverse (Pair.left B).asEquivalence

instance : B.lift.IsEquivalence :=
  inferInstanceAs (Pair.left B).asEquivalence.inverse.IsEquivalence

/-- The left projection inverts `lift`. -/
def liftIso (X : TwistedDouble ω) : (B.lift.obj X).fst ≅ X :=
  (Pair.left B).asEquivalence.counitIso.app X

lemma lift_map {X Y : TwistedDouble ω} (f : X ⟶ Y) :
    Pair.Hom.fst (B.lift.map f) = (B.liftIso X).hom ≫ f ≫ (B.liftIso Y).inv :=
  Functor.fun_inv_map (Pair.left B) X Y f

/-- The braided functor from the left center to the right center. -/
def functor : TwistedDouble ω ⥤ TwistedDouble ω' := B.lift ⋙ Pair.right B

instance : B.functor.Braided := inferInstanceAs (B.lift ⋙ Pair.right B).Braided

instance : B.functor.IsEquivalence := inferInstanceAs (B.lift ⋙ Pair.right B).IsEquivalence

lemma functor_mat {X Y : TwistedDouble ω} (f : X ⟶ Y) :
    (B.functor.map f).f.mat = (B.lift.obj X).iso.ψ 1 *
      ((B.liftIso X).hom.f.mat * (f.f.mat * (B.liftIso Y).inv.f.mat)) *
        (B.lift.obj Y).iso.φ 1 := by
  refine (Pair.snd_eq (B.lift.map f)).trans ?_
  rw [lift_map]
  rfl

private lemma sandwich_add {a b c d e f : Type} [Fintype b] [Fintype c] [Fintype d] [Fintype e]
    (m : Matrix a b ℂ) (n : Matrix b c ℂ) (x y : Matrix c d ℂ) (u : Matrix d e ℂ)
    (v : Matrix e f ℂ) :
    m * (n * ((x + y) * u)) * v = m * (n * (x * u)) * v + m * (n * (y * u)) * v := by
  simp only [Matrix.add_mul, Matrix.mul_add]

private lemma sandwich_smul {a b c d e f : Type} [Fintype b] [Fintype c] [Fintype d] [Fintype e]
    (m : Matrix a b ℂ) (n : Matrix b c ℂ) (r : ℂ) (x : Matrix c d ℂ) (u : Matrix d e ℂ)
    (v : Matrix e f ℂ) :
    m * (n * ((r • x) * u)) * v = r • (m * (n * (x * u)) * v) := by
  simp only [Matrix.smul_mul, Matrix.mul_smul]

instance : B.functor.Additive where
  map_add {X Y f g} := Pair.mat_ext (by
    refine (B.functor_mat _).trans (Eq.trans ?_
      (congrArg₂ (· + ·) (B.functor_mat f) (B.functor_mat g)).symm)
    exact sandwich_add _ _ _ _ _ _)

instance : B.functor.Linear ℂ where
  map_smul {X Y} f r := Pair.mat_ext (by
    refine (B.functor_mat _).trans (Eq.trans ?_ (congrArg (r • ·) (B.functor_mat f)).symm)
    exact sandwich_smul _ _ _ _ _ _)

/-- A nonzero transformation from the left action of `X` to the right action of `Y`
gives a nonzero map from the image of `X`. -/
lemma image_hom {X : TwistedDouble ω} {Y : TwistedDouble ω'} (D : B.Intertwiner X Y)
    (h : D.φ 1 ≠ 0) : ∃ f : B.functor.obj X ⟶ Y, f ≠ 0 := by
  let P := B.lift.obj X
  let e := B.liftIso X
  refine ⟨P.iso.forwardHom D e.hom, fun z => h ?_⟩
  have m : P.iso.forward D e.hom = 0 := congrArg (fun f => f.f.mat) z
  have t := P.iso.forward_mul D e.hom
  rw [m, Matrix.mul_zero] at t
  have c : e.inv.f.mat * e.hom.f.mat = 1 := congrArg (fun f => f.f.mat) e.inv_hom_id
  rw [← Matrix.one_mul (D.φ 1), ← c, Matrix.mul_assoc, ← t, Matrix.mul_zero]

/-- The image of a simple object is detected by one nonzero transformation. -/
theorem image_simple [DecidableEq G] [DecidableEq H] {X : TwistedDouble ω} {Y : TwistedDouble ω'} [Simple X] [Simple Y]
    (D : B.Intertwiner X Y) (h : D.φ 1 ≠ 0) : Nonempty (B.functor.obj X ≅ Y) := by
  obtain ⟨f, ne⟩ := B.image_hom D h
  have := simple_obj B.functor X
  have := isIso_of_hom_simple ne
  exact ⟨asIso f⟩

/-- An invertible bimodule category gives a linear braided equivalence of centers. -/
theorem braidedLift : Nonempty B.functor.Braided ∧ B.functor.IsEquivalence ∧
    B.functor.Linear ℂ := ⟨⟨inferInstance⟩, inferInstance, inferInstance⟩

end
end WeylLib.Cohomology.TwistedDouble.PointedBimodule
