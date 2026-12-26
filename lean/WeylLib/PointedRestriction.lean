import WeylLib.PointedInduction
import WeylLib.PointedModules

/-! Inverting induction. For any action the matrices of h and h⁻¹
identify the section block with the h-block. No permutation or
diagonal form of the submitted action is assumed. -/
namespace WeylLib.Pointed.Orbit
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A}
  (D : Orbit R Q) [Fintype D.H] [DecidableEq D.H]
  (M : Action D.H)

omit [Fintype D.H] [DecidableEq D.H] in
theorem component_mul (a : A) (h : D.H) :
    D.component (a*h.val) = D.component a * h := by
  have e : D.π h.val = 1 := h.property
  apply Subtype.ext
  simp [component,e,div_eq_mul_inv,mul_assoc,mul_comm,mul_left_comm]

abbrev restriction : Graded D.twist where
  I := {i : M.X.I // D.component (M.X.deg i) = 1}
  deg i := D.π (M.X.deg i.val)

theorem section_degree (i : (D.restriction M).I) (h : D.H) :
    (D.extension (D.restriction M)).deg (i,h) = M.X.deg i.val * h.val := by
  have t := D.free_degree (M.X.deg i.val) h
  rwa [i.property,one_mul] at t
def resolve : (D.induced (D.restriction M)).X ⟶ M.X where
  mat p j := M.op p.2 p.1.val j
  preserves _ _ t := (D.section_degree M _ _).trans (M.shift _ _ _ t)

def retract : M.X ⟶ (D.induced (D.restriction M)).X where
  mat i p := M.op p.2⁻¹ i p.1.val
  preserves i p t := by
    have e : M.X.deg i * p.2.val⁻¹ = M.X.deg p.1.val := M.shift _ _ _ t
    exact (mul_inv_eq_iff_eq_mul.mp e).trans (D.section_degree M p.1 p.2).symm

theorem resolve_retract : D.resolve M ≫ D.retract M = 𝟙 _ := by
  apply Map.ext
  rintro ⟨i,h⟩ ⟨j,k⟩
  change (M.op h * M.op k⁻¹) i.val j.val =
    (if (i,h) = (j,k) then 1 else 0)
  rw [M.op_mul]
  by_cases e : h = k
  · subst k
    simp [Matrix.one_apply,Subtype.ext_iff]
  · have z : M.op (h*k⁻¹) i.val j.val = 0 := by
      by_contra n
      have t := congrArg D.component (M.shift _ _ _ n)
      rw [component_mul,i.property,j.property,one_mul] at t
      exact e (mul_inv_eq_one.mp t)
    simp [z,e]

theorem retract_resolve : D.retract M ≫ D.resolve M = 𝟙 _ := by
  apply Map.ext
  intro i j
  let h := D.component (M.X.deg i)
  let P := fun k => D.component (M.X.deg k) = 1
  change (∑ p : (D.restriction M).I × D.H, M.op p.2⁻¹ i p.1.val * M.op p.2 p.1.val j) =
    (1:Matrix M.X.I M.X.I ℂ) i j
  rw [Fintype.sum_prod_type,Finset.sum_comm,Fintype.sum_eq_single h]
  · have t : M.op h⁻¹ * M.op h = 1 := by rw [M.op_mul,inv_mul_cancel,M.op_one]
    rw [← t,Matrix.mul_apply]
    let g := fun k => M.op h⁻¹ i k * M.op h k j
    refine (Finset.sum_subtype (p:=P) (Finset.univ.filter P)
      (by simp) g).symm.trans ?_
    apply Finset.sum_subset (Finset.filter_subset _ _)
    intro k _ hk
    by_contra n
    have e := congrArg D.component (M.shift _ _ _ (left_ne_zero_of_mul n))
    rw [component_mul] at e
    exact hk (Finset.mem_filter.mpr ⟨Finset.mem_univ _, e.symm.trans (mul_inv_cancel h)⟩)
  · intro l hl
    apply Finset.sum_eq_zero
    intro k _
    by_contra n
    have e := congrArg D.component (M.shift _ _ _ (left_ne_zero_of_mul n))
    rw [component_mul,k.property] at e
    exact hl (mul_inv_eq_one.mp e).symm

theorem resolve_comm (l : D.H) :
    (D.induced (D.restriction M)).op l * (D.resolve M).mat =
      (D.resolve M).mat * M.op l := by
  apply Matrix.ext
  rintro ⟨i,h⟩ j
  change (∑ p : (D.restriction M).I × D.H, (if (i,h*l) = p then (1:ℂ) else 0) *
    M.op p.2 p.1.val j) = (M.op h * M.op l) i.val j
  simp [ite_mul,M.op_mul]

theorem retract_comm (l : D.H) :
    M.op l * (D.retract M).mat =
      (D.retract M).mat * (D.induced (D.restriction M)).op l := by
  have a : (D.resolve M).mat * (D.retract M).mat = 1 :=
    congrArg Map.mat (D.resolve_retract M)
  have b : (D.retract M).mat * (D.resolve M).mat = 1 :=
    congrArg Map.mat (D.retract_resolve M)
  have t := congrArg (fun f => (D.retract M).mat * f * (D.retract M).mat) (D.resolve_comm M l)
  dsimp only at t
  rw [← Matrix.mul_assoc _ (D.resolve M).mat (M.op l),b,Matrix.one_mul,
      ← Matrix.mul_assoc _ ((D.induced _).op l) (D.resolve M).mat,
      Matrix.mul_assoc _ (D.resolve M).mat (D.retract M).mat,a,Matrix.mul_one] at t
  exact t.symm

def counit : D.induced (D.restriction M) ≅ M where
  hom := ⟨D.resolve M,D.resolve_comm M⟩
  inv := ⟨D.retract M,D.retract_comm M⟩
  hom_inv_id := Action.Hom.ext (D.resolve_retract M)
  inv_hom_id := Action.Hom.ext (D.retract_resolve M)

instance : D.extensionFunctor.EssSurj where
  mem_essImage M := ⟨D.restriction M,⟨D.counit M⟩⟩

instance : D.extensionFunctor.IsEquivalence where

def actionEquivalence : D.RightModule ≌ Action D.H :=
  D.equivalence.symm.trans D.extensionFunctor.asEquivalence

end
end WeylLib.Pointed.Orbit
