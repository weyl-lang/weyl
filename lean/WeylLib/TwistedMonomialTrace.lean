import WeylLib.TwistedMonomialSimple
import WeylLib.TwistedBoundaryBranching

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

namespace Monomial
variable (A B : Monomial ω)

theorem spin (z : ℂ) (h : ∀ i, A.move i (A.V.deg i) = i ∧ (A.c i (A.V.deg i) : ℂ) = z) :
    rotation A.obj = z • 𝟙 A.obj := by
  apply Center.ext
  apply Map.ext
  intro (i : A.V.I) (j : A.V.I)
  change act A.obj (A.V.deg i) i j = z * (1:Matrix A.V.I A.V.I ℂ) i j
  erw [A.act_eq,(h i).1,(h i).2,Matrix.one_apply]
  split_ifs <;> simp

theorem inv_braid : (β_ A.obj B.obj).inv.f = (A.exchange B.V).inv := by
  erw [← cancel_epi (A.exchange B.V).hom, Iso.hom_inv_id]
  exact congrArg (fun f => f.f) (β_ A.obj B.obj).hom_inv_id

theorem inv_entry (i : A.V.I) (j : B.V.I) (k : B.V.I) (l : A.V.I) :
    (β_ B.obj A.obj).inv.f.mat (i,j) (k,l) =
      if B.move k (A.V.deg l) = j ∧ l=i then ↑((B.c k (A.V.deg l))⁻¹) else 0 := by
  erw [inv_braid]
  change (if (B.cross A.V).symm (i,j) = (k,l) then
    ↑((B.c ((B.cross A.V).symm (i,j)).1 (A.V.deg ((B.cross A.V).symm (i,j)).2))⁻¹)
    else (0:ℂ)) = _
  have iff : (B.cross A.V).symm (i,j) = (k,l) ↔ B.move k (A.V.deg l) = j ∧ l=i := by
    rw [Equiv.symm_apply_eq]
    change (i,j) = (l,B.move k (A.V.deg l)) ↔ _
    simp [eq_comm,and_comm]
  by_cases e : (B.cross A.V).symm (i,j) = (k,l)
  · rw [ite_eq_left e,ite_eq_left (iff.mp e),e]
  · rw [ite_eq_right e,ite_eq_right (mt iff.mpr e)]

theorem inverse_trace :
    trace (A.obj ⊗ B.obj) ((β_ B.obj A.obj).inv ≫ (β_ A.obj B.obj).inv) =
      ∑ i : A.V.I, ∑ j : B.V.I,
        if B.move j (A.V.deg i) = j ∧ A.move i (B.V.deg j) = i then
          ↑((B.c j (A.V.deg i))⁻¹ * (A.c i (B.V.deg j))⁻¹) else (0:ℂ) := by
  change (∑ i : A.V.I × B.V.I, ∑ j : B.V.I × A.V.I,
    (β_ B.obj A.obj).inv.f.mat i j * (β_ A.obj B.obj).inv.f.mat j i) = _
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  erw [Fintype.sum_eq_single (j,i),inv_entry,inv_entry]
  · simp [ite_and,ite_mul,mul_ite]; split_ifs <;> rfl
  · rintro ⟨k,l⟩ ne
    erw [inv_entry,inv_entry]
    split_ifs <;> simp_all

end Monomial

namespace Electric

def coords [DecidableEq G] (V : Graded ω) (g : G) : (V ⟶ line ω g) ≃ₗ[ℂ] ({i // V.deg i = g} → ℂ) where
  toFun f i := f.mat i.val ()
  invFun v := {
    mat i _ := if e : V.deg i = g then v ⟨i,e⟩ else 0
    preserves := by intro i _ h; split at h <;> first | assumption | contradiction }
  left_inv f := Map.ext (by
    rintro i ⟨⟩
    change (if _e : V.deg i = g then f.mat i () else 0) = f.mat i ()
    split
    · rfl
    · next ne => exact (not_not.mp (fun h => ne (f.preserves _ _ h))).symm)
  right_inv v := by funext i; exact dite_eq_left i.property
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

variable [Fintype G] [DecidableEq G]

theorem branch_rank (X : TwistedDouble ω) (g : G) :
    Module.finrank ℂ (free X ⟶ induced (line ω g)) =
      Fintype.card {i // X.1.deg i = g} := by
  let e : (free X ⟶ induced (line ω g)) ≃ₗ[ℂ] (X ⟶ Induction.obj (line ω g)) :=
    (algebra ω).freeHomLinear X (induced (line ω g))
  exact e.finrank_eq.trans ((Induction.homEquiv X (line ω g)).finrank_eq.trans
    ((coords X.1 g).finrank_eq.trans (Module.finrank_pi _)))

end Electric
end
end WeylLib.Cohomology.TwistedDouble
