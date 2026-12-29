import WeylLib.TwistedInductionLift

/-! The orbit of the electric algebra is detected by the tensor category of
internal modules, with its coequalizer tensor product. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Topo
open scoped WeylLib.Topo.CondensableAlgebra
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : LagrangianAlgebra (TwistedDouble ω))

/-- Induction lifted to the center identifies the given boundary with the
electric one. Taking its braided inverse gives the requested direction. -/
theorem image_of_moduleEquivalence
    (Φ : A.Modules ⥤ Graded ω) [Φ.IsEquivalence] [Φ.Monoidal] [Φ.Additive] [Φ.Linear ℂ] :
    ∃ (B : TwistedDouble ω ⥤ TwistedDouble ω) (_ : B.IsEquivalence) (_ : B.Braided)
      (_ : B.Additive) (_ : B.Linear ℂ),
      Nonempty (B.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X) := by
  let H := inductionLift A.toCondensableAlgebra Φ
  let : H.IsEquivalence := inductionLift_equivalence _ _
  let e := H.asEquivalence
  let : e.functor.Monoidal := show H.Monoidal from inferInstance
  let : e.functor.Braided := show H.Braided from inferInstance
  let : e.functor.Additive := show H.Additive from inferInstance
  let : e.functor.Linear ℂ := show H.Linear ℂ from inferInstance
  exact image_of_free_lift A Φ (Functor.Monoidal.εIso Φ).symm e (fun _ => ⟨Iso.refl _⟩)

/-- The Lagrangian algebra criterion for a twisted finite group double. -/
theorem electric_orbit_iff :
    (∃ (B : TwistedDouble ω ⥤ TwistedDouble ω) (_ : B.IsEquivalence) (_ : B.Braided)
      (_ : B.Additive) (_ : B.Linear ℂ),
      Nonempty (B.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X)) ↔
    (∃ Φ : A.Modules ⥤ Graded ω, Φ.IsEquivalence ∧ Nonempty Φ.Monoidal ∧
      Φ.Additive ∧ Φ.Linear ℂ) := by
  constructor
  · rintro ⟨B,hB,b,a,l,h⟩
    exact moduleEquivalence_of_image A B h
  · rintro ⟨Φ,h,⟨m⟩,a,l⟩
    exact image_of_moduleEquivalence A Φ
end
end WeylLib.Cohomology.TwistedDouble
