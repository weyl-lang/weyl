import WeylLib.TwistedDoubleStabilizerPoint

/-!
# The stabilizer of the electric algebra

A complex-linear braided autoequivalence of `Z(Vec_G^ω)` fixes the electric
Lagrangian algebra if and only if it is monoidally isomorphic to the functor
of a gauge automorphism `(e, η)`. An autoequivalence sending pure charges to
pure charges is already of this form.
-/
namespace WeylLib.Cohomology.TwistedDouble.Stabilizer
open CategoryTheory MonoidalCategory BraidedCategory Graded Twist Topo Induction
open Topo.CentralPoint
open scoped MonObj
noncomputable section
attribute [local instance] Functor.monObjObj
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.IsEquivalence] [F.Braided]
  [F.Additive] [Functor.Linear ℂ F]

/-- Objects supported on the identity flux. -/
def Charge (X : TwistedDouble ω) : Prop := ∀ i, X.1.deg i = 1

omit [Fintype G] [DecidableEq G] in
theorem Charge.of_iso {X Y : TwistedDouble ω} (h : Charge X) (e : X ≅ Y) : Charge Y := by
  intro j
  have q := congrArg (fun f : Y ⟶ Y => f.f.mat j j) e.inv_hom_id
  have ne : (∑ i, e.inv.f.mat j i * e.hom.f.mat i j) ≠ 0 := by
    rw [show (∑ i, e.inv.f.mat j i * e.hom.f.mat i j) = (1 : Matrix Y.1.I Y.1.I ℂ) j j from q,
      Matrix.one_apply_eq]
    exact one_ne_zero
  obtain ⟨i,_,hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero ne
  exact (e.inv.f.preserves j i (left_ne_zero_of_mul hi)).trans (h i)

theorem gauge_of_charge (h : Charge (F.obj (Electric.bulk ω))) :
    ∃ (A : GaugeAuto ω) (e : A.centerFunctor ≅ F), NatTrans.IsMonoidal e.hom := by
  have : Nonempty (F.obj (Electric.bulk ω)).1.I := Fintype.card_pos_iff.mp (by
    rw [preserves_card]
    exact Fintype.card_pos_iff.mpr ⟨((),1)⟩)
  have : IsCommMonObj (Electric.bulk ω) := Electric.comm ω
  obtain ⟨c⟩ := exists_point (F.obj (Electric.bulk ω)) h
  exact ⟨(pointed F c).gauge, (pointed F c).natIso, inferInstance⟩

/-- The stabilizer theorem. -/
theorem fixes_iff :
    Nonempty (F.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅ Mon.mk (Electric.algebra ω).X) ↔
      ∃ (A : GaugeAuto ω) (e : A.centerFunctor ≅ F), NatTrans.IsMonoidal e.hom := by
  constructor
  · rintro ⟨e⟩
    have i : Electric.bulk ω ≅ F.obj (Electric.bulk ω) := ((Mon.forget _).mapIso e).symm
    exact gauge_of_charge F (Charge.of_iso (X := Electric.bulk ω) (fun q : Unit × G => Electric.neutral q.2) i)
  · rintro ⟨A,e,m⟩
    exact ⟨((Functor.mapMonNatIso e).app _).symm ≪≫ A.electricIso⟩

omit [F.IsEquivalence] [F.Braided] [Functor.Linear ℂ F] in
/-- Simple objects generate: a functor sending pure charges among the simple
objects to pure charges sends every pure charge to a pure charge. -/
theorem charge_image {r : ℕ} (P : Fin r → TwistedDouble ω)
    (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ P i)) (p : Fin r → Fin r)
    (a : Symmetry.Acts P F p) (h : ∀ i, Charge (P i) → Charge (P (p i)))
    (X : TwistedDouble ω) (hX : Charge X) : Charge (F.obj X) := by
  obtain ⟨S⟩ := Topo.Split.Dimension.semisimple (dimension ω) X
  intro k
  have total : ∑ j, F.map (S.pr j) ≫ F.map (S.inc j) = 𝟙 (F.obj X) := by
    rw [← F.map_id, ← S.full, F.map_sum]
    exact Finset.sum_congr rfl fun j _ => (F.map_comp _ _).symm
  have entry : ∑ j, (F.map (S.pr j) ≫ F.map (S.inc j)).f.mat k k ≠ 0 := by
    let ev : (F.obj X ⟶ F.obj X) →+ ℂ := {
      toFun := fun f => f.f.mat k k
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
    have t := congrArg ev total
    rw [map_sum] at t
    refine ne_of_eq_of_ne t ?_
    change (1 : Matrix (F.obj X).1.I (F.obj X).1.I ℂ) k k ≠ 0
    rw [Matrix.one_apply_eq]
    exact one_ne_zero
  obtain ⟨j,_,hj⟩ := Finset.exists_ne_zero_of_sum_ne_zero entry
  obtain ⟨l,_,hl⟩ := Finset.exists_ne_zero_of_sum_ne_zero
    (show ∑ l, (F.map (S.pr j)).f.mat k l * (F.map (S.inc j)).f.mat l k ≠ 0 from hj)
  refine ((F.map (S.pr j)).f.preserves k l (left_ne_zero_of_mul hl)).trans ?_
  obtain ⟨i,⟨e⟩⟩ := complete (S.obj j) (S.simple j)
  have part : Charge (S.obj j) := by
    intro m
    have q := congrArg (fun f => f.f.mat m m) (S.diag j)
    have ne : (∑ n, (S.inc j).f.mat m n * (S.pr j).f.mat n m) ≠ 0 := by
      refine ne_of_eq_of_ne q ?_
      change (1 : Matrix (S.obj j).1.I (S.obj j).1.I ℂ) m m ≠ 0
      rw [Matrix.one_apply_eq]
      exact one_ne_zero
    obtain ⟨n,_,hn⟩ := Finset.exists_ne_zero_of_sum_ne_zero ne
    exact ((S.inc j).f.preserves m n (left_ne_zero_of_mul hn)).trans (hX n)
  exact Charge.of_iso (h i (Charge.of_iso part e)) ((a i).some.symm ≪≫ (F.mapIso e).symm) l

/-- A braided autoequivalence permuting the pure charges among the simple
objects is given by a gauge automorphism. -/
theorem gauge_of_labels {r : ℕ} (P : Fin r → TwistedDouble ω)
    (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ P i)) (p : Fin r → Fin r)
    (a : Symmetry.Acts P F p) (h : ∀ i, Charge (P i) → Charge (P (p i))) :
    ∃ (A : GaugeAuto ω) (e : A.centerFunctor ≅ F), NatTrans.IsMonoidal e.hom :=
  gauge_of_charge F (charge_image F P complete p a h _ fun q : Unit × G => Electric.neutral q.2)

end
end WeylLib.Cohomology.TwistedDouble.Stabilizer
