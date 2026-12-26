import WeylLib.Topo

/-! The identity symmetry lifts and fixes the entire algebra structure
on every boundary, including the specified separability splitting. -/
namespace WeylLib.Topo
open CategoryTheory MonoidalCategory MonObj Functor.LaxMonoidal Functor.OplaxMonoidal
universe v u w
variable {C : Type u} [FusionCategory.{v} C] [BraidedCategory C] {I : Type w}

structure IdentityLift (X : I → C) (p : I → I) : Prop where
  equivalence : (𝟭 C).IsEquivalence
  braided : Nonempty (𝟭 C).Braided
  realizes : ∀ i, Nonempty ((𝟭 C).obj (X i) ≅ X (p i))
  unit : ∀ A : LagrangianAlgebra C,
    ε (𝟭 C) ≫ (𝟭 C).map η[A.X] = η[A.X]
  product : ∀ A : LagrangianAlgebra C,
    Functor.LaxMonoidal.μ (𝟭 C) A.X A.X ≫ (𝟭 C).map μ[A.X] = μ[A.X]
  splitting : ∀ A : LagrangianAlgebra C,
    (𝟭 C).map A.splitMul ≫ δ (𝟭 C) A.X A.X = A.splitMul

theorem identityLift (X : I → C) (p : I → I) (hp : ∀ i, p i = i) : IdentityLift X p where
  equivalence := inferInstance
  braided := ⟨inferInstance⟩
  realizes i := ⟨eqToIso (congrArg X (hp i).symm)⟩
  unit _ := Category.id_comp _
  product _ := Category.id_comp _
  splitting _ := Category.comp_id _

end WeylLib.Topo
