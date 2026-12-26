import WeylLib.ChiralTwist
import WeylLib.ChiralMonodromy

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory BraidedCategory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]
    {D : Symbols L} {B : Crossing L ℂ} (s : D.BraidLaw B) (r : D.Rotation)

include s r in
theorem Rotation.detect_point (i : L) (central : ∀ j,
    D.cross D.R (point i) (point j) ≫ D.cross D.R (point j) (point i) =
      𝟙 (D.pair (point i) (point j))) : i = 0 := by
  by_contra hn
  obtain ⟨j,k,hk,bad⟩ := r.detect i hn
  have pos : Nontrivial (D.pair (point i) (point j) k) :=
    (finrank_pos_iff (R := ℂ)).mp (by rw [rank_path,ite_eq_left hk]; decide)
  obtain ⟨x,hx⟩ := exists_ne (0 : D.pair (point i) (point j) k)
  have hm := monodromy s i j k
  rw [central j] at hm
  apply bad
  apply smul_left_injective (R := ℂ) hx
  dsimp only
  rw [one_smul]
  exact congrArg (fun f => f x) hm.symm

include s r in
theorem Rotation.nondegenerate :
    letI := D.monoidal s.toFusion
    letI := s.braided
    ∀ X : Family L, Simple X →
      (∀ Y, (β_ X Y).hom ≫ (β_ Y X).hom = 𝟙 (X ⊗ Y)) → Nonempty (X ≅ 𝟙_ (Family L)) := by
  let := D.monoidal s.toFusion
  let := s.braided
  intro X hX central
  obtain ⟨i,⟨e⟩⟩ := simple_label X
  have hi : i = 0 := by
    apply Rotation.detect_point s r
    intro j
    let Y := point j
    change (β_ (point i) Y).hom ≫ (β_ Y (point i)).hom = 𝟙 (point i ⊗ Y)
    rw [← cancel_epi (e.hom ▷ Y),← Category.assoc,braiding_naturality_left,
      Category.assoc,braiding_naturality_right,← Category.assoc,central Y,
      Category.id_comp,Category.comp_id]
  subst i
  obtain ⟨u⟩ := iso_of_ranks (point (0 : L)) (one L)
    (fun i => (rank_ofRanks _ i).trans (rank_one_grade i).symm)
  exact ⟨e ≪≫ u⟩

/-- Modular structure from the actual braiding. A nontransparent channel
for each nonunit label rules out all other transparent simples. -/
@[instance_reducible] def modular (d : D.Duality) (p : D.Positive) :
    WeylLib.Topo.ModularCategory (Family L) := by
  letI := fusion d p
  letI := s.braided
  exact {
    toFusionCategory := fusion d p
    braided := s.braided
    twist := r.iso
    balance := Rotation.tensor r s
    dual_twist := turn_mate d
    nondegenerate := Rotation.nondegenerate s r }

end
end WeylLib.Chiral.Symbols
