import WeylLib.DoubleBoundary
import Mathlib.GroupTheory.FiniteAbelian.Basic

namespace WeylLib.Topo.DoubleRep

open WeylLib.Ribbon WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
noncomputable section

variable {A : Type} [CommGroup A] [Finite A] {β : A → A → ℂ}

omit [Finite A] in
def pairing (b : AltBichar ⊤ β) : A →* A →* ℂˣ where
  toFun x := {
    toFun := fun y => Units.mk0 (β x y) (b.ne_zero x (Subgroup.mem_top _) y (Subgroup.mem_top _))
    map_one' := Units.ext (b.one_right (Subgroup.mem_top _))
    map_mul' := fun y z => Units.ext (b.mul_right _ (Subgroup.mem_top _) y (Subgroup.mem_top _)
      z (Subgroup.mem_top _)) }
  map_one' := MonoidHom.ext fun y => Units.ext (b.one_left (Subgroup.mem_top y))
  map_mul' := fun x y => MonoidHom.ext fun z => Units.ext
    (b.mul_left x (Subgroup.mem_top _) y (Subgroup.mem_top _) z (Subgroup.mem_top _))

theorem cyclicComponents (b : AltBichar ⊤ β) :
    ∃ (I : Type) (_ : Fintype I) (p : I → A →* A),
      (∀ x, ∏ i, p i x = x) ∧ ∀ i x y, pairing b (p i x) (p i y) = 1 := by
  classical
  obtain ⟨I,fi,n,_,⟨e⟩⟩ := CommGroup.equiv_prod_multiplicative_zmod_of_finite A
  let C := fun i => Multiplicative (ZMod (n i))
  let j := fun i => e.symm.toMonoidHom.comp (MonoidHom.mulSingle C i)
  let p : I → A →* A := fun i => {
    toFun := fun x => j i (e x i)
    map_one' := by simp
    map_mul' := by intros; simp }
  refine ⟨I,fi,p,?_,?_⟩
  · intro x
    apply e.injective
    rw [map_prod]
    funext k
    rw [Finset.prod_apply,Finset.prod_eq_single_of_mem k (Finset.mem_univ _)]
    · simp [p,j]
    · intro i _ hi
      simp [p,j,Ne.symm hi]
  · intro i x y
    change pairing b (j i (e x i)) (j i (e y i)) = 1
    obtain ⟨g,h⟩ := exists_zpow_surjective (C i)
    obtain ⟨r,hr⟩ := h (e x i)
    obtain ⟨s,hs⟩ := h (e y i)
    have diag : pairing b (j i g) (j i g) = 1 := Units.ext (b.diag _ (Subgroup.mem_top _))
    rw [← hr,← hs,map_zpow,map_zpow,map_zpow,MonoidHom.zpow_apply,map_zpow,diag,one_zpow,one_zpow]

theorem triangular (b : AltBichar ⊤ β) :
    ∃ w : A →* A →* ℂˣ, ∀ x y, w x y / w y x = pairing b x y := by
  classical
  obtain ⟨I,fi,p,expand,diag⟩ := cyclicComponents b
  let e := Fintype.equivFin I
  let f (x y : A) := ∏ i : I, ∏ j : I,
    if e i < e j then pairing b (p i x) (p j y) else 1
  let w : A →* A →* ℂˣ := {
    toFun := fun x => {
      toFun := f x
      map_one' := by simp [f]
      map_mul' := by
        intro y z
        simp only [f,map_mul,← Finset.prod_mul_distrib]
        apply Finset.prod_congr rfl
        intro i _
        apply Finset.prod_congr rfl
        intro j _
        split <;> simp }
    map_one' := MonoidHom.ext fun y => by change f 1 y = 1; simp [f]
    map_mul' := by
      intro x y
      apply MonoidHom.ext
      intro z
      change f (x*y) z = f x z * f y z
      simp only [f,map_mul,MonoidHom.mul_apply,← Finset.prod_mul_distrib]
      apply Finset.prod_congr rfl
      intro i _
      apply Finset.prod_congr rfl
      intro j _
      split <;> simp }
  refine ⟨w,fun x y => ?_⟩
  have full : pairing b x y = ∏ i, ∏ j, pairing b (p i x) (p j y) := by
    change (pairing b).flip y x = _
    conv => lhs; rw [← expand x,map_prod]
    apply Finset.prod_congr rfl
    intro i _
    change pairing b (p i x) y = _
    conv => lhs; rw [← expand y,map_prod]
  change f x y / f y x = _
  unfold f
  conv => lhs; rhs; rw [Finset.prod_comm]
  rw [full,← Finset.prod_div_distrib]
  apply Finset.prod_congr rfl
  intro i _
  rw [← Finset.prod_div_distrib]
  apply Finset.prod_congr rfl
  intro j _
  rcases lt_trichotomy (e i) (e j) with h | h | h
  · simp [h,not_lt_of_ge h.le]
  · obtain rfl := e.injective h
    simp [diag]
  · rw [ite_eq_right (not_lt_of_ge h.le),ite_eq_left h,one_div]
    symm
    apply eq_inv_of_mul_eq_one_left
    exact Units.ext (b.swap (Subgroup.mem_top _) (Subgroup.mem_top _))

variable {G : Type} [Group G]

theorem cocycle_of_alternating [Fintype G] {B : G → G → ℂ} (b : AltBichar ⊤ B) :
    ∃ ω : G → G → ℂˣ, (∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d)) ∧
      (∀ a, ω 1 a = 1) ∧ (∀ x y, ‖(ω x y : ℂ)‖ = 1) ∧
      ∀ x y, B x y = ↑(ω x y / ω y x) := by
  classical
  obtain ⟨C,⟨alt,eq⟩,_⟩ := b.descend
  have : Finite (Group.Abelianization G) := Finite.of_surjective _ (Group.Abelianization.surjective_of G)
  obtain ⟨w,hw⟩ := triangular alt
  let q : G →* Group.Abelianization G := Group.Abelianization.of
  refine ⟨fun x y => w (q x) (q y),?_,?_,?_,?_⟩
  · intro a b d
    simp only [map_mul,MonoidHom.mul_apply]
    rw [← mul_assoc,mul_comm _ (w (q b) (q d))]
  · intro a
    simp
  · intro x y
    let f : G →* ℂ := (Units.coeHom ℂ).comp ((w (q x)).comp q)
    exact (f.isOfFinOrder (isOfFinOrder_of_finite y)).norm_eq_one
  · intro x y
    rw [hw]
    exact (eq x y).symm

variable [Fintype G] [DecidableEq G]

theorem consistent_boundary (P : Ribbon G ℂ) (ok : Consistent P) :
    ∃ L : LagrangianAlgebra (DoubleRep G),
      ∀ a t, Commute a t → bulkCharacter P a t = character L.X a t := by
  classical
  obtain ⟨H,B,b,rfl⟩ := (consistent_iff_paper_on_support P).mp ok
  obtain ⟨ω,c,n,_,eq⟩ := cocycle_of_alternating ((paperEquations_iff _).mp b)
  have alt := (paperEquations_on_subgroup H B).mp b
  refine ⟨boundary H ω c n,?_⟩
  intro a t h
  let := Fintype.ofFinite (G ⧸ H)
  change bulkCharacter (twisted H B) a t = character (ofSpace (DoubleModule.channels H ω c)) a t
  rw [induced_character H alt Quotient.out (transversal H),
    character_formula H ω c Quotient.out (transversal H)]
  apply Finset.sum_congr rfl
  intro i _
  let x := source a i.out
  let y := source t i.out
  change (if x ∈ H ∧ y ∈ H then B x y else 0) = inducedValue H ω x y
  by_cases hx : x ∈ H
  · by_cases hy : y ∈ H
    · have comm : Commute (⟨x,hx⟩ : H) ⟨y,hy⟩ := by
        apply Subtype.ext
        simpa [x,y,source,MulAut.conj_apply] using (h.map (MulAut.conj i.out⁻¹)).eq
      simpa [inducedValue,fixedWeight,hx,hy,comm] using eq ⟨x,hx⟩ ⟨y,hy⟩
    · simp [inducedValue,fixedWeight,hx,hy]
  · simp [inducedValue,hx]

end
end WeylLib.Topo.DoubleRep
