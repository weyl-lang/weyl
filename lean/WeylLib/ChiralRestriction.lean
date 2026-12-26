import WeylLib.SymmetryPresentation
import WeylLib.ChiralWitness

/-! The chiral simple labels are pairs. The reflected search uses the
row-major numbering of the submitted tensor product table. -/
namespace WeylLib.Chiral
open Topo Topo.DoubleRep RibbonCheck
noncomputable section
universe v u
variable {p : Polynomial} {r : ℕ} [NeZero r]

def Entry.coefficients (a : Entry p) : Value :=
  (rational a.values).map ((a.den : ℚ)⁻¹ * ·)

theorem Entry.eval_coefficients (z : ℂ) (a : Entry p) :
    Scalar.eval z a.coefficients = a.eval z := by
  rw [coefficients,Scalar.scale]
  simp [Entry.eval,div_eq_mul_inv,mul_comm]

namespace Input

abbrev pairIndex : Fin (r * r) ≃ Fin r × Fin r := finProdFinEquiv.symm

def turnValue (W : Witness p) (i : Fin (r * r)) :=
  (spin W (pairIndex i).1 (pairIndex i).2).coefficients

def linkValue (W : Witness p) (i j : Fin (r * r)) :=
  (link W (pairIndex i).1 (pairIndex i).2 (pairIndex j).1 (pairIndex j).2).coefficients

def flatten {C : Type u} [M : ModularCategory.{v} C] {P : Fin r × Fin r → C}
    (W : Witness p) (z : ℂ)
    (R : Symmetry.Presentation P (fun i => Entry.eval z (spin W i.1 i.2))
      (fun i j => Entry.eval z (link W i.1 i.2 j.1 j.2))) :
    Symmetry.Presentation (fun i => P (pairIndex i))
      (fun i => Scalar.eval z (turnValue W i)) (fun i j => Scalar.eval z (linkValue W i j)) where
  labels := pairIndex.trans R.labels
  iso _ := R.iso _
  complete X h := by
    obtain ⟨i,hi⟩ := R.complete X h
    exact ⟨pairIndex.symm i,by simpa using hi⟩
  unit := by
    have h : pairIndex (0 : Fin (r*r)) = (0 : Fin r × Fin r) := by
      apply finProdFinEquiv.injective
      rw [pairIndex,Equiv.apply_symm_apply]
      apply Fin.ext
      simp [finProdFinEquiv]
    rw [h]
    exact R.unit
  spin i := (R.spin _).trans (Entry.eval_coefficients z _).symm
  link := R.link.imp (fun h i j => (h _ _).trans (Entry.eval_coefficients z _).symm)
    (fun h i j => (h _ _).trans (Entry.eval_coefficients z _).symm)

end Input
end
end WeylLib.Chiral
