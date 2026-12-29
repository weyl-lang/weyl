import WeylLib.TwistedDoubleElectricRecognition
import WeylLib.CondensableTransportMonoidal

/-! Boundary module categories of braided images of the electric algebra. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Topo
open scoped WeylLib.Topo.CondensableAlgebra
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : LagrangianAlgebra (TwistedDouble ω))

local instance : MonoidalCategory (Electric.Modules ω) :=
  CondensableAlgebra.moduleMonoidal (Electric.algebra ω).toCondensableAlgebra

private theorem inverse_comp {C D E : Type*} [Category C] [Category D] [Category E]
    [MonoidalCategory C] [MonoidalCategory D] [MonoidalCategory E]
    [Preadditive C] [Preadditive D] [Preadditive E]
    [Linear ℂ C] [Linear ℂ D] [Linear ℂ E]
    (P : C ⥤ D) (Q : D ⥤ E) [P.IsEquivalence] [Q.IsEquivalence] [P.Monoidal] [Q.Monoidal]
    [P.Additive] [Q.Additive] [P.Linear ℂ] [Q.Linear ℂ] :
    ∃ Φ : E ⥤ C, Φ.IsEquivalence ∧ Nonempty Φ.Monoidal ∧ Φ.Additive ∧ Φ.Linear ℂ :=
  inverse_linear_monoidal (P ⋙ Q)

/-- A braided image of the electric algebra has the same relative module category. -/
theorem moduleEquivalence_of_image
    (F : TwistedDouble ω ⥤ TwistedDouble ω)
    [F.Braided] [F.IsEquivalence] [F.Additive] [F.Linear ℂ]
    (h : Nonempty (F.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X)) :
    letI := A.toCondensableAlgebra.moduleMonoidal
    ∃ Φ : A.Modules ⥤ Graded ω, Φ.IsEquivalence ∧ Nonempty Φ.Monoidal ∧
      Φ.Additive ∧ Φ.Linear ℂ := by
  let T : Electric.Modules ω ⥤ A.Modules := CondensableAlgebra.Transport.functor (A := (Electric.algebra ω).toCondensableAlgebra)
    (B := A.toCondensableAlgebra) F h.some.symm
  let : T.Monoidal := (CondensableAlgebra.Transport.core
    (A := (Electric.algebra ω).toCondensableAlgebra) (B := A.toCondensableAlgebra)
    F h.some.symm).toMonoidal
  let : (Electric.induce ω).Monoidal := (Electric.core ω).toMonoidal
  let : T.IsEquivalence := by exact inferInstanceAs ((CondensableAlgebra.Transport.functor (A := (Electric.algebra ω).toCondensableAlgebra) (B := A.toCondensableAlgebra) F h.some.symm).IsEquivalence)
  let : T.Additive := by exact inferInstanceAs ((CondensableAlgebra.Transport.functor (A := (Electric.algebra ω).toCondensableAlgebra) (B := A.toCondensableAlgebra) F h.some.symm).Additive)
  let : T.Linear ℂ := by exact inferInstanceAs ((CondensableAlgebra.Transport.functor (A := (Electric.algebra ω).toCondensableAlgebra) (B := A.toCondensableAlgebra) F h.some.symm).Linear ℂ)
  exact inverse_comp (D := Electric.Modules ω) (Electric.induce ω) T

/-- Recover the target algebra from any braided equivalence of centers lifting
the free module functor along the specified equivalence of module categories. -/
theorem image_of_free_lift
    (Φ : A.Modules ⥤ Graded ω) [Φ.IsEquivalence] [Φ.Additive] [Φ.Linear ℂ]
    (unit : Φ.obj (Mod.regular A.X) ≅ 𝟙_ (Graded ω))
    (e : TwistedDouble ω ≌ TwistedDouble ω) [e.functor.Braided]
    [e.functor.Additive] [e.functor.Linear ℂ]
    (lift : ∀ X, Nonempty (Φ.obj (A.freeObj X) ≅ (e.functor.obj X).1)) :
    ∃ (B : TwistedDouble ω ⥤ TwistedDouble ω) (_ : B.IsEquivalence) (_ : B.Braided)
      (_ : B.Additive) (_ : B.Linear ℂ),
      Nonempty (B.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X) :=
  inverse_sends_electric A e (electric_of_free_lift A Φ unit e.functor lift)

end
end WeylLib.Cohomology.TwistedDouble
