import WeylLib.ChiralLabels

namespace WeylLib.Chiral.Symbols
open CategoryTheory CategoryTheory.Limits Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L]

scoped instance familyBiproducts : HasFiniteBiproducts (Family L) := Abelian.hasFiniteBiproducts

theorem from_point_rank (a : L) (Y : Family L) :
    finrank ℂ (point a ⟶ Y) = finrank ℂ (Y a) := by
  rw [hom_rank]
  simp [point,ite_mul]

def components {n : ℕ} (U : Family L) (f : Fin n → Family L) :
    (U ⟶ ⨁ f) ≃ₗ[ℂ] (∀ j, U ⟶ f j) where
  toFun g := fun j => g ≫ biproduct.π f j
  invFun g := biproduct.lift g
  left_inv g := by apply biproduct.hom_ext; intro j; simp
  right_inv g := by funext j; simp
  map_add' f g := by funext j; exact Preadditive.add_comp _ _ _ _ _ _
  map_smul' c f := by funext j; exact Linear.smul_comp _ _ _ c _ _

theorem sum_rank {n : ℕ} (f : Fin n → Family L) (a : L) :
    finrank ℂ ((⨁ f) a) = ∑ j, finrank ℂ (f j a) := by
  have eqn := (components (point a) f).finrank_eq
  let : ∀ j, FiniteDimensional ℂ (point a ⟶ f j) := fun j => homFinite _ _
  rw [finrank_pi_fintype] at eqn
  simpa only [from_point_rank] using eqn

omit [Fintype L] [DecidableEq L] in
theorem iso_of_ranks (X Y : Family L) (eqn : ∀ i, finrank ℂ (X i) = finrank ℂ (Y i)) :
    Nonempty (X ≅ Y) := by
  let e (i : L) := (FiniteDimensional.nonempty_linearEquiv_of_finrank_eq (eqn i)).some
  refine ⟨CategoryTheory.Pi.isoMk fun i =>
    ⟨FGModuleCat.ofHom (e i).toLinearMap, FGModuleCat.ofHom (e i).symm.toLinearMap,?_,?_⟩⟩
  · apply FGModuleCat.hom_ext
    exact LinearMap.ext fun x => (e i).symm_apply_apply x
  · apply FGModuleCat.hom_ext
    exact LinearMap.ext fun y => (e i).apply_symm_apply y

theorem decomposition (X : Family L) :
    ∃ (n : ℕ) (f : Fin n → L), Nonempty (X ≅ ⨁ fun j => point (f j)) := by
  let I := Σ i, Fin (finrank ℂ (X i))
  let e : Fin (Fintype.card I) ≃ I := (Fintype.equivFin I).symm
  refine ⟨Fintype.card I,fun j => (e j).1,iso_of_ranks _ _ ?_⟩
  intro a
  rw [sum_rank,Equiv.sum_comp e (fun i : I => finrank ℂ (point i.1 a)),Fintype.sum_sigma]
  simp [point]

end
end WeylLib.Chiral.Symbols
