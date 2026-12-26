import WeylLib.ChiralMonodromy
import WeylLib.ChiralLagrangian
import WeylLib.ModularObstructions

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module WeylLib.Topo WeylLib.Topo.ModularCategory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L]

def element (a : L) : point a a := fun _ => 1

omit [Fintype L] in
theorem scalar_element (a : L) (x : point a a) : ∃ c : ℂ, x = c • element a := by
  let i : Fin (if a = a then 1 else 0) := ⟨0,by simp⟩
  refine ⟨x i,?_⟩
  change x = fun j => x i * 1
  funext j
  have h : j = i := by
    apply Fin.ext
    have hj := j.isLt
    simp at hj
    exact hj
  rw [h,mul_one]

def evaluate (a : L) (X : Family L) : (point a ⟶ X) →ₗ[ℂ] X a where
  toFun f := app f a (element a)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def pointHom (a : L) (X : Family L) : (point a ⟶ X) ≃ₗ[ℂ] X a := by
  have : FiniteDimensional ℂ (point a ⟶ X) := homFinite _ _
  have inj : Function.Injective (evaluate a X) := by
    intro f g eq
    apply Symbols.ext
    intro i x
    by_cases hi : i = a
    · subst i
      obtain ⟨c,rfl⟩ := scalar_element a x
      rw [map_smul,map_smul]
      exact congrArg (fun y : X a => c • y) eq
    · simp [point_zero _ _ hi x]
  exact LinearEquiv.ofBijective _ ⟨inj,
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank (from_point_rank a X)).mp inj⟩

theorem trace_component (a : L) (X : Family L) (f : X ⟶ X) :
    LinearMap.trace ℂ (point a ⟶ X) (Linear.rightComp ℂ _ f) =
    LinearMap.trace ℂ (X a) (app f a) := by
  rw [← LinearMap.trace_conj' _ (pointHom a X)]
  congr 1
  apply LinearMap.ext
  intro x
  obtain ⟨g,rfl⟩ := (pointHom a X).surjective x
  simp only [LinearEquiv.conj_apply,LinearMap.comp_apply,LinearEquiv.coe_coe,
    LinearEquiv.symm_apply_apply]
  rfl

variable [Zero L] {D : Symbols L} (B : Crossing L ℂ) (p : D.Positive)

include p in
/-- Trace in the Hom-from-simple definition of the modular invariants.
No assumption of integral dimensions is made. -/
theorem concrete_trace {X : Family (L × L)} (f : X ⟶ X) :
    (∑ i : Fin (Fintype.card (L × L)),
      ↑((D.paired B).fpdim (point ((Fintype.equivFin (L × L)).symm i))) *
      LinearMap.trace ℂ (point ((Fintype.equivFin (L × L)).symm i) ⟶ X)
        (Linear.rightComp ℂ _ f)) = D.close X (app f) := by
  rw [Equiv.sum_comp (Fintype.equivFin (L × L)).symm
    (fun a => ↑((D.paired B).fpdim (point a)) *
      LinearMap.trace ℂ (point a ⟶ X) (Linear.rightComp ℂ _ f))]
  apply Finset.sum_congr rfl
  intro i _
  rw [trace_component,p.closed,D.loop]

end
end WeylLib.Chiral.Symbols
