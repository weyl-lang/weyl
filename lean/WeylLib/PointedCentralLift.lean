import WeylLib.PointedCondensation

/-! The equivalence on the center and its effect on the actual monoid
objects, using the same functor and tensorator for both conclusions. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology
open scoped Classical MonObj
noncomputable section
variable {q : ℕ} [NeZero q] {I : Type} {C : Chart q I} {p : I → I} {v w : I → ℕ}
open GroupAlgebra

instance : (Realize.functor q).Linear ℂ where map_smul := by intros; rfl
instance {A : Type} [CommGroup A] {R : Pairing A} (L : Lift R) :
    L.regrade.Additive where map_add := rfl
instance {A : Type} [CommGroup A] {R : Pairing A} (L : Lift R) :
    L.regrade.Linear ℂ where map_smul := by intros; rfl

abbrev Chart.Support.gradedMon (S : C.Support v) : Mon (Bulk q) :=
  Mon.mk (carrier S.subgroup)

def Chart.Support.centralIso (S : C.Support v) :
    (Realize.functor q).mapMon.obj S.gradedMon ≅ S.algebra.toMon := by
  refine Mon.mkIso (Iso.refl _) ?_ ?_
  · erw [Iso.refl_hom,Category.comp_id]
    apply Center.ext
    change (𝟙 _ ≫ ((Realize.functor q).map (GroupAlgebra.unit S.subgroup)).f) = _
    rw [Category.id_comp]
    rfl
  · erw [Iso.refl_hom,Category.comp_id,id_tensorHom_id,Category.id_comp]
    apply Center.ext
    change (𝟙 _ ≫ ((Realize.functor q).map (GroupAlgebra.product S.subgroup)).f) = _
    rw [Category.id_comp]
    rfl

variable [Finite I] (F : C.Symmetry p)

abbrev Chart.Symmetry.central : Z q ⥤ Z q :=
  (Realize.functor q).asEquivalence.inverse ⋙ F.lift.regrade ⋙ Realize.functor q

@[instance_reducible] def Chart.Symmetry.centralBraided : F.central.Braided := by
  letI := (double q).braided
  letI := Realize.braided q
  letI := F.lift.braided
  let e := (Realize.functor q).asEquivalence
  letI : e.functor.Braided := Realize.braided q
  letI := e.inverseMonoidal
  letI := Topo.ModularCategory.braidedInverse e
  exact inferInstanceAs (e.inverse ⋙ F.lift.regrade ⋙ Realize.functor q).Braided

theorem braidedPresentation :
    Nonempty F.central.Braided ∧ F.central.IsEquivalence ∧ F.central.Linear ℂ ∧
      ∀ i, Nonempty (F.central.obj (charge (C.c i)).obj ≅ (charge (C.c (p i))).obj) := by
  let e := (Realize.functor q).asEquivalence
  let _ : e.functor.Additive := inferInstanceAs (Realize.functor q).Additive
  let _ : e.functor.Linear ℂ := inferInstanceAs ((Realize.functor q).Linear ℂ)
  refine ⟨⟨F.centralBraided⟩,inferInstance,?_,?_⟩
  · exact inferInstanceAs ((e.inverse ⋙ F.lift.regrade ⋙ Realize.functor q).Linear ℂ)
  intro i
  refine ⟨(F.lift.regrade ⋙ Realize.functor q).mapIso (e.unitIso.app (line (C.c i))).symm ≪≫ ?_⟩
  change Realize.obj (line (F.perm (C.c i))) ≅ _
  rw [F.perm_apply,Realize.on_line]

variable (S : C.Support v) (T : C.Support w)
  (h : ∀ i, v i = w (p i))
  (hj : ∀ i j, v i = 1 → v j = 1 → F.u * (C.c i).1.toAdd * (C.c j).2.toAdd = 0)

def Chart.Symmetry.gradedIso :
    F.lift.regrade.mapMon.obj S.gradedMon ≅ T.gradedMon := by
  refine Mon.mkIso (F.lift.algebraIso _ _ (F.image S T h)) ?_ ?_
  · exact (Category.assoc _ _ _).trans (F.lift.preserves_unit _ _ (F.image S T h))
  · exact (Category.assoc _ _ _).trans
      (F.lift.preserves_product _ _ (F.image S T h) (F.identity S hj))

include h hj in
set_option maxHeartbeats 700000 in
theorem transport :
    letI := F.centralBraided
    Nonempty (F.central.mapMon.obj S.algebra.toMon ≅ T.algebra.toMon) := by
  let := (double q).braided
  let := Realize.braided q
  let := F.lift.braided
  let e := (Realize.functor q).asEquivalence
  let _ : e.functor.Braided := Realize.braided q
  let := e.inverseMonoidal
  let := Topo.ModularCategory.braidedInverse e
  let u := e.mapMon.unitIso.app S.gradedMon
  let i : e.inverse.mapMon.obj S.algebra.toMon ≅ S.gradedMon :=
    e.inverse.mapMon.mapIso S.centralIso.symm ≪≫ u.symm
  let l := F.lift.regrade.mapMon.mapIso i ≪≫ F.gradedIso S T h hj
  let r := (Realize.functor q).mapMon.mapIso l ≪≫ T.centralIso
  let j := (Functor.mapMonCompIso (F := e.inverse)
    (G := F.lift.regrade ⋙ Realize.functor q)).app S.algebra.toMon
  let k := (Functor.mapMonCompIso (F := F.lift.regrade)
    (G := Realize.functor q)).app (e.inverse.mapMon.obj S.algebra.toMon)
  exact ⟨j ≪≫ k ≪≫ r⟩

end
end WeylLib.Pointed
