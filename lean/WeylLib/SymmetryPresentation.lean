import WeylLib.ModularObstructions

namespace WeylLib.Topo.Symmetry
open CategoryTheory MonoidalCategory ModularCategory
noncomputable section
universe v u
variable {r : ℕ} [NeZero r] {C : Type u} [M : ModularCategory.{v} C]

/-- The presentation includes an isomorphism to each abstract representative,
so the action below is independent of any ordering chosen for them. -/
structure Presentation {I : Type} [Zero I] (P : I → C) (T : I → ℂ) (S : I → I → ℂ) where
  labels : I ≃ Fin M.rank
  iso : ∀ i, P i ≅ M.representative (labels i)
  complete : ∀ X, Simple X → ∃ i, Nonempty (X ≅ P i)
  unit : Nonempty (P 0 ≅ 𝟙_ C)
  spin : ∀ i, linkT (labels i) = T i
  link : (∀ i j, inverseLinkS (labels i) (labels j) = S i j) ∨
    (∀ i j, linkS (labels i) (labels j) = S i j)

variable {P : Fin r → C} {T : Fin r → ℂ} {S : Fin r → Fin r → ℂ}
  (R : Presentation P T S)
  (F : C ⥤ C) [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F]

def Acts (P : Fin r → C) (F : C ⥤ C) (p : Fin r → Fin r) :=
  ∀ i, Nonempty (F.obj (P i) ≅ P (p i))

include R in
omit [F.Braided] [F.Additive] [Functor.Linear ℂ F] in
theorem Presentation.action : ∃ p, Acts P F p := by
  have h (i) : Simple (P i) := (Simple.iff_of_iso (R.iso i)).mpr (M.simple _)
  choose p hp using fun i => R.complete (F.obj (P i)) (simple_obj F _)
  exact ⟨p,hp⟩

include R in
theorem Presentation.necessary {p : Fin r → Fin r} (a : Acts P F p) :
    Function.Injective p ∧ p 0 = 0 ∧ (∀ i, T (p i) = T i) ∧
    (∀ i j, S (p i) (p j) = S i j) := by
  let f := fun i => R.labels (p (R.labels.symm i))
  have eq (i) : f (R.labels i) = R.labels (p i) := by simp [f]
  let e (i) : F.obj (M.representative i) ≅ M.representative (f i) :=
    F.mapIso (eqToIso (congrArg M.representative (R.labels.apply_symm_apply i).symm) ≪≫
      (R.iso (R.labels.symm i)).symm) ≪≫ (a _).some ≪≫ R.iso _
  obtain ⟨inj,vac,spin,forward,link⟩ := ModularCategory.necessary F f e (R.labels 0)
    ((R.iso 0).symm ≪≫ R.unit.some)
  refine ⟨fun i j h => R.labels.injective (inj.1 ?_),R.labels.injective ?_,?_,?_⟩
  · rw [eq,eq,h]
  · rw [← eq,vac]
  · intro i
    rw [← R.spin,← R.spin,← eq,spin]
  · intro i j
    rcases R.link with h | h
    · rw [← h,← h,← eq,← eq,link]
    · rw [← h,← h,← eq,← eq,forward]

end
end WeylLib.Topo.Symmetry
