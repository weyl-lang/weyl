import WeylLib.ChiralLinear
import Mathlib.CategoryTheory.Simple

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module
noncomputable section
variable {L : Type} {X Y : Family L}

/-- A morphism's image is the family of images of its linear components.
This also connects the graded irreducibility criterion to Mathlib's Simple. -/
theorem Irreducible.simple (h : Irreducible X) : Simple X := by
  constructor
  intro Y f mono
  constructor
  · intro iso hz
    obtain ⟨i,hi⟩ := h.1
    obtain ⟨x,hx⟩ := exists_ne (0 : X i)
    have eq := IsIso.inv_hom_id f
    have he : (𝟙 X) = (0 : X ⟶ X) := eq.symm.trans (by simp [hz])
    exact hx (congrArg (fun u => app u i x) he)
  · intro hn
    have nonzero : ∃ i, Nontrivial (LinearMap.range (app f i)) := by
      by_contra! hall
      apply hn
      apply Symbols.ext
      intro i x
      have hs := hall i
      exact congrArg Subtype.val
        (Subsingleton.elim (⟨app f i x,x,rfl⟩ : LinearMap.range (app f i)) 0)
    have surj (i : L) : Function.Surjective (app f i) :=
      LinearMap.range_eq_top.mp (h.2 _ nonzero i)
    have epi : Epi f := by
      constructor
      intro Z a b hab
      apply Symbols.ext
      intro i x
      obtain ⟨y,rfl⟩ := surj i x
      exact congrArg (fun u => app u i y) hab
    exact isIso_of_mono_of_epi f

def atGrade (e : X ≅ Y) (i : L) : X i ≃ₗ[ℂ] Y i :=
  LinearEquiv.ofLinearMap (app e.hom i) (app e.inv i)
    (LinearMap.ext fun x => congrArg (fun f => app f i x) e.inv_hom_id)
    (LinearMap.ext fun x => congrArg (fun f => app f i x) e.hom_inv_id)

theorem point_distinct [DecidableEq L] (i j : L) (h : Nonempty (point i ≅ point j)) :
    i = j := by
  obtain ⟨e⟩ := h
  have eq := (atGrade e i).finrank_eq
  by_contra ne
  simp [point,ne] at eq

theorem rank_one_grade [Zero L] [DecidableEq L] (i : L) :
    finrank ℂ (one L i) = if i = 0 then 1 else 0 := by
  change finrank ℂ ({_u : Unit // i = 0} → ℂ) = _
  by_cases hi : i = 0 <;> simp [hi]

theorem simple_one (L : Type) [Zero L] [DecidableEq L] : Simple (one L) :=
  Irreducible.simple ((irreducible_iff _).mpr ⟨0,rank_one_grade⟩)

theorem hom_rank [Fintype L] (X Y : Family L) :
    finrank ℂ (X ⟶ Y) = ∑ i, finrank ℂ (X i) * finrank ℂ (Y i) := by
  change finrank ℂ (∀ i, X i ⟶ Y i) = _
  rw [finrank_pi_fintype]
  apply Finset.sum_congr rfl
  intro i _
  let e : (X i ⟶ Y i) ≃ₗ[ℂ] (X i →ₗ[ℂ] Y i) :=
    InducedCategory.homLinearEquiv.trans ModuleCat.homLinearEquiv
  rw [e.finrank_eq,Module.finrank_linearMap]

theorem from_unit_rank [Zero L] [DecidableEq L] [Fintype L] (Y : Family L) :
    finrank ℂ (one L ⟶ Y) = finrank ℂ (Y 0) := by
  rw [hom_rank]
  simp only [rank_one_grade,ite_mul,one_mul,zero_mul,Finset.sum_ite_eq',Finset.mem_univ,ite_true]

end
end WeylLib.Chiral.Symbols
