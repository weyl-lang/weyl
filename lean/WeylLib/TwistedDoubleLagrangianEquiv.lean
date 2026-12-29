import WeylLib.TwistedDoubleStabilizer
import WeylLib.TwistedBoundaryMonoidal

/-! Transport of the electric algebra by inverse equivalences and uniqueness
of a braided lift modulo the gauge stabilizer. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Topo
open scoped WeylLib.Topo.CondensableAlgebra
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : LagrangianAlgebra (TwistedDouble ω))

theorem inverse_linear_monoidal {C D : Type*} [Category C] [Category D]
    [MonoidalCategory C] [MonoidalCategory D] [Preadditive C] [Preadditive D]
    [Linear ℂ C] [Linear ℂ D] (P : C ⥤ D) [P.IsEquivalence] [P.Monoidal]
    [P.Additive] [P.Linear ℂ] :
    ∃ Φ : D ⥤ C, Φ.IsEquivalence ∧ Nonempty Φ.Monoidal ∧ Φ.Additive ∧ Φ.Linear ℂ := by
  let e := P.asEquivalence
  let : e.functor.Monoidal := show P.Monoidal from inferInstance
  let : e.functor.Additive := show P.Additive from inferInstance
  let : e.functor.Linear ℂ := show P.Linear ℂ from inferInstance
  exact ⟨e.inverse, inferInstance, ⟨e.inverseMonoidal⟩, inferInstance, inferInstance⟩

local instance : MonoidalCategory (Electric.Modules ω) :=
  CondensableAlgebra.moduleMonoidal (Electric.algebra ω).toCondensableAlgebra

/-- The relative tensor product on the electric boundary recovers the graded category. -/
theorem Electric.moduleEquivalence (ω : Twist G) :
    ∃ Φ : Electric.Modules ω ⥤ Graded ω,
      Φ.IsEquivalence ∧ Nonempty Φ.Monoidal ∧ Φ.Additive ∧ Φ.Linear ℂ := by
  let : (Electric.induce ω).Monoidal := (Electric.core ω).toMonoidal
  exact inverse_linear_monoidal (Electric.induce ω)

variable (F : TwistedDouble ω ⥤ TwistedDouble ω) (e : TwistedDouble ω ≌ TwistedDouble ω)
  [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F]
  [e.functor.Braided] [e.functor.Additive] [Functor.Linear ℂ e.functor]

/-- Invert a braided identification of the boundary with the electric algebra. -/
theorem inverse_sends_electric
    (h : Nonempty (e.functor.mapMon.obj (Mon.mk A.X) ≅ Mon.mk (Electric.algebra ω).X)) :
    ∃ (B : TwistedDouble ω ⥤ TwistedDouble ω) (_ : B.IsEquivalence) (_ : B.Braided)
      (_ : B.Additive) (_ : B.Linear ℂ),
      Nonempty (B.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X) := by
  let im := e.inverseMonoidal
  let ib := Topo.ModularCategory.braidedInverse e
  exact ⟨e.inverse, inferInstance, inferInstance, inferInstance, inferInstance,
    ⟨e.inverse.mapMon.mapIso h.some.symm ≪≫ (e.mapMon.unitIso.app _).symm⟩⟩

/-- Two braided lifts with the same target algebra differ by a gauge automorphism. -/
theorem gauge_difference
    (f : Nonempty (F.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X))
    (h : Nonempty (e.functor.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk A.X)) :
    letI := e.inverseMonoidal
    ∃ (B : GaugeAuto ω) (i : B.centerFunctor ≅ F ⋙ e.inverse),
      NatTrans.IsMonoidal i.hom := by
  let im := e.inverseMonoidal
  let ib := Topo.ModularCategory.braidedInverse e
  apply (Stabilizer.fixes_iff (F ⋙ e.inverse)).mp
  exact ⟨Functor.mapMonCompIso.app _ ≪≫ e.inverse.mapMon.mapIso (f.some ≪≫ h.some.symm) ≪≫
    (e.mapMon.unitIso.app _).symm⟩

end
end WeylLib.Cohomology.TwistedDouble
